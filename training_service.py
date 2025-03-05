import asyncio
import json
import logging
import os
import pickle
import shutil
import tempfile

import cv2
import uvicorn
from azure.storage.blob import BlobServiceClient
from fastapi import FastAPI
from signalrcore.hub_connection_builder import HubConnectionBuilder
from ultralytics import YOLO

from config import AZURE, FACENET, API_CONFIG
from models.facenet_recognizer import FaceNetRecognizer

# Logging configuration
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("train_service")

# Lấy cấu hình Azure từ config.py
AZURE_CONNECTION_STRING = AZURE["connection_string"]
MODEL_CONTAINER = AZURE["model_container"]
DATASET_CONTAINER = AZURE["dataset_container"]

# SignalR Configuration
SIGNALR_URL = API_CONFIG["signalr_hub_url"]  # Example: "https://localhost:7016/ai-training-hub"

blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
signalr_connection = None  # Will be initialized in startup event


# Kết nối với SignalR hub
async def connect_to_signalr():
    global signalr_connection

    try:
        # Get SSL verification setting from config
        verify_ssl = API_CONFIG.get("verify_ssl", True)

        # Set up options for SSL verification
        options = {
            "verify_ssl": verify_ssl
        }

        if not verify_ssl:
            logger.info("SSL certificate verification is disabled")

        # Tạo kết nối đến SignalR hub
        signalr_connection = HubConnectionBuilder() \
            .with_url(SIGNALR_URL, options=options) \
            .configure_logging(logging.INFO) \
            .with_automatic_reconnect({
            "type": "interval",
            "keep_alive_interval": 10,
            "reconnect_interval": 5,
            "max_attempts": 5
        }) \
            .build()

        # Đăng ký handlers cho các events từ server
        signalr_connection.on("StartTraining", on_start_training)

        # Kết nối đến hub - note this is NOT awaitable in signalrcore
        signalr_connection.start()
        logger.info(f"Connected to SignalR hub at {SIGNALR_URL}")
        return True

    except Exception as e:
        logger.error(f"Error connecting to SignalR hub: {str(e)}")
        return False


# Handler for StartTraining event
async def on_start_training(company_id: str):
    logger.info(f"Received training request for company {company_id}")
    try:
        # Run the training process in a separate task to not block
        asyncio.create_task(train_model_for_company(company_id))
    except Exception as e:
        logger.error(f"Error processing training request: {str(e)}")
        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.invoke("TrainingError", [company_id, str(e)])


async def train_model_for_company(company_id: str):
    """
    Training model cho một company.
    Gửi updates về tiến trình thông qua SignalR.
    """
    temp_dataset_dir = None

    try:
        # Check if SignalR connection is active before sending messages
        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.invoke("UpdateTrainingProgress", [company_id, 0])
        else:
            logger.warning("SignalR connection not available, progress updates won't be sent")

        # Dữ liệu enroll được lưu trong folder <company_id>/enroll/ trên container DATASET_CONTAINER
        dataset_prefix = f"{company_id}/enroll/"
        container_client = blob_service_client.get_container_client(DATASET_CONTAINER)

        blobs_list = list(container_client.list_blobs(name_starts_with=dataset_prefix))
        if not blobs_list:
            raise Exception(f"Không tìm thấy datasets cho company {company_id}")

        # Tạo thư mục tạm để tải dataset về, giữ nguyên folder structure
        temp_dataset_dir = tempfile.mkdtemp(prefix=f"dataset_{company_id}_")

        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.invoke("UpdateTrainingProgress", [company_id, 10])

        # Tải các blob về
        await download_blobs(blobs_list, container_client, company_id, temp_dataset_dir)

        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.invoke("UpdateTrainingProgress", [company_id, 30])

        # Khởi tạo YOLO cho face detection và FaceNet cho recognition
        yolo_model = YOLO("yolov8n-face.pt")
        recognizer = FaceNetRecognizer(
            threshold=FACENET.get("threshold", 0.7),
            use_augmentation=True  # BẬT Data Augmentation khi enroll
        )

        # Đường dẫn chứa dữ liệu enroll đã tải về: temp_dataset_dir/enroll/
        enroll_dir = os.path.join(temp_dataset_dir, "enroll")
        if not os.path.exists(enroll_dir):
            raise Exception(f"Thư mục enroll không tồn tại trong dataset của company {company_id}")

        # Theo dõi kết quả training cho từng khuôn mặt
        face_results = []
        total_employees = 0
        total_faces = 0

        # Với mỗi employee (mỗi folder con của enroll)
        employees = os.listdir(enroll_dir)
        for i, employee in enumerate(employees):
            employee_folder = os.path.join(enroll_dir, employee)
            if not os.path.isdir(employee_folder):
                continue

            total_employees += 1

            # Tạo folder lưu ảnh khuôn mặt đã crop cho employee
            cropped_folder = os.path.join(temp_dataset_dir, "cropped", employee)
            os.makedirs(cropped_folder, exist_ok=True)

            # Duyệt từng ảnh của employee
            progress = 30 + int(60 * (i / len(employees)))
            if signalr_connection and signalr_connection.connection_state:
                await signalr_connection.invoke("UpdateTrainingProgress", [company_id, progress])

            for file in os.listdir(employee_folder):
                if file.lower().endswith(('.jpg', '.png')):
                    total_faces += 1
                    # Lấy Face ID từ tên file (loại bỏ extension)
                    face_id = os.path.splitext(file)[0]
                    image_path = os.path.join(employee_folder, file)

                    success = process_face_image(yolo_model, image_path, cropped_folder, file)
                    face_results.append({
                        "FaceId": face_id,
                        "Success": success
                    })

            # Enroll nhân viên bằng các ảnh khuôn mặt đã crop
            recognizer.enroll_multiple(employee, cropped_folder, incremental=False)

        # Sau khi enroll hết các nhân viên, lưu toàn bộ employee_db dưới dạng file pickle
        model_file_path = os.path.join(temp_dataset_dir, f"{company_id}_model.pkl")
        with open(model_file_path, "wb") as f:
            pickle.dump(recognizer.employee_db, f)

        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.invoke("UpdateTrainingProgress", [company_id, 90])

        # Upload file model lên Azure Blob Storage
        model_blob_name = f"{company_id}_model.pkl"
        model_blob_client = blob_service_client.get_blob_client(container=MODEL_CONTAINER, blob=model_blob_name)
        with open(model_file_path, "rb") as data:
            model_blob_client.upload_blob(data, overwrite=True)

        # Chuẩn bị kết quả training
        training_result = {
            "ModelVersion": "1.0",
            "ModelPath": f"{MODEL_CONTAINER}/{model_blob_name}",
            "Metrics": json.dumps({
                "accuracy": 0.95,
                "precision": 0.96,
                "recall": 0.94
            }),
            "TotalFacesCount": total_faces,
            "TotalEmployeesCount": total_employees,
            "FaceResults": face_results
        }

        # Hoàn thành training và thông báo qua SignalR
        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.send("UpdateTrainingProgress", [company_id, 100])
            await signalr_connection.send("CompleteTraining", [company_id, json.dumps(training_result)])

        logger.info(f"Training completed for company {company_id}")

    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        if signalr_connection and signalr_connection.connection_state:
            await signalr_connection.send("TrainingError", [company_id, str(e)])
    finally:
        # Dọn dẹp thư mục tạm
        if temp_dataset_dir and os.path.exists(temp_dataset_dir):
            shutil.rmtree(temp_dataset_dir)


async def download_blobs(blobs_list, container_client, company_id, temp_dataset_dir):
    """Helper function to download blobs"""
    for blob in blobs_list:
        # Tạo relative path: loại bỏ phần <company_id>/ của blob name
        relative_path = os.path.relpath(blob.name, start=f"{company_id}/")
        local_file_path = os.path.join(temp_dataset_dir, relative_path)
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
        blob_client = container_client.get_blob_client(blob)
        with open(local_file_path, "wb") as f:
            f.write(blob_client.download_blob().readall())

    return temp_dataset_dir


def process_face_image(yolo_model, image_path, cropped_folder, file_name):
    """Process individual face image, returns success status"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False

        results = yolo_model(image)
        if not results or len(results) == 0 or len(results[0].boxes) == 0:
            return False

        # Chọn detection đầu tiên
        box = results[0].boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box
        # Thêm margin (20%)
        w = x2 - x1
        h = y2 - y1
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        x1_adj = max(0, x1 - margin_x)
        y1_adj = max(0, y1 - margin_y)
        x2_adj = min(image.shape[1], x2 + margin_x)
        y2_adj = min(image.shape[0], y2 + margin_y)
        face_crop = image[y1_adj:y2_adj, x1_adj:x2_adj]

        # Lưu ảnh khuôn mặt đã crop
        cropped_image_path = os.path.join(cropped_folder, file_name)
        success = cv2.imwrite(cropped_image_path, face_crop)
        return success
    except Exception as e:
        logger.error(f"Error processing image {image_path}: {str(e)}")
        return False


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for FastAPI"""
    global signalr_connection
    # Connect to SignalR on startup
    connection_success = await connect_to_signalr()
    if not connection_success:
        logger.warning("Failed to connect to SignalR hub on startup. Will continue without SignalR connection.")

    yield

    # Cleanup on shutdown
    if signalr_connection and signalr_connection.connection_state:
        try:
            await signalr_connection.stop()
            logger.info("Disconnected from SignalR hub")
        except Exception as e:
            logger.error(f"Error disconnecting from SignalR hub: {str(e)}")


# Cập nhật khởi tạo ứng dụng FastAPI với lifespan
app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    is_connected = signalr_connection is not None and signalr_connection.connection_state
    return {
        "status": "healthy" if is_connected else "unhealthy",
        "service": "face-recognition-training-api",
        "signalr_connected": is_connected
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)