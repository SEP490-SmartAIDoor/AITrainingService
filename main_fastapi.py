# main_fastapi.py

import os
import io
import tempfile
import shutil
import pickle

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from azure.storage.blob import BlobServiceClient
import uvicorn
import cv2

from ultralytics import YOLO

from config import AZURE, FACENET
from models.facenet_recognizer import FaceNetRecognizer

# Lấy cấu hình Azure từ config.py
AZURE_CONNECTION_STRING = AZURE["connection_string"]
MODEL_CONTAINER = AZURE["model_container"]
DATASET_CONTAINER = AZURE["dataset_container"]

app = FastAPI()

blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)


@app.get("/models/{company_id}")
async def download_model(company_id: str):
    """
    Endpoint download model đã train cho company_id từ Azure Blob Storage.
    File model được giả định có tên: <company_id>_model.pkl trong container MODEL_CONTAINER.
    """
    model_blob_name = f"{company_id}_model.pkl"
    try:
        blob_client = blob_service_client.get_blob_client(container=MODEL_CONTAINER, blob=model_blob_name)
        stream = io.BytesIO()
        download_stream = blob_client.download_blob()
        stream.write(download_stream.readall())
        stream.seek(0)
        return StreamingResponse(
            stream,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename={model_blob_name}"}
        )
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model không tồn tại cho company {company_id}: {str(e)}")

@app.get("/health")
async def health_check():
    """
    Health check endpoint for container orchestration.
    Returns 200 OK if the service is running.
    """
    return {"status": "healthy", "service": "face-recognition-api"}

@app.post("/train/{company_id}")
async def train_model(company_id: str):
    """
    Endpoint training model cho từng company.
    Quy trình:
    1. Lấy datasets từ Azure Blob Storage (container DATASET_CONTAINER) với cấu trúc:
         <company_id>/enroll/<employee_name>/*.jpg
    2. Tải về giữ nguyên folder structure vào thư mục tạm.
    3. Với mỗi employee:
         - Duyệt các ảnh trong folder enroll
         - Sử dụng YOLO (yolov8n-face.pt) để phát hiện khuôn mặt, crop khuôn mặt (có margin)
         - Lưu ảnh khuôn mặt đã crop vào folder tạm riêng
         - Enroll nhân viên bằng FaceNet (tạo embedding) từ các ảnh đã crop
    4. Lưu toàn bộ employee_db (model) dưới dạng file pickle.
    5. Upload file model lên container MODEL_CONTAINER với tên <company_id>_model.pkl.
    """
    # Dữ liệu enroll được lưu trong folder <company_id>/enroll/ trên container DATASET_CONTAINER
    dataset_prefix = f"{company_id}/enroll/"
    container_client = blob_service_client.get_container_client(DATASET_CONTAINER)

    blobs_list = list(container_client.list_blobs(name_starts_with=dataset_prefix))
    if not blobs_list:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy datasets cho company {company_id}")

    # Tạo thư mục tạm để tải dataset về, giữ nguyên folder structure
    temp_dataset_dir = tempfile.mkdtemp(prefix=f"dataset_{company_id}_")

    try:
        for blob in blobs_list:
            # Tạo relative path: loại bỏ phần <company_id>/ của blob name
            relative_path = os.path.relpath(blob.name, start=f"{company_id}/")
            local_file_path = os.path.join(temp_dataset_dir, relative_path)
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            blob_client = container_client.get_blob_client(blob)
            with open(local_file_path, "wb") as f:
                f.write(blob_client.download_blob().readall())

        # Khởi tạo YOLO cho face detection và FaceNet cho recognition
        yolo_model = YOLO("yolov8n-face.pt")
        recognizer = FaceNetRecognizer(
            threshold=FACENET.get("threshold", 0.7),
            use_augmentation=True  # BẬT Data Augmentation khi enroll
        )

        # Đường dẫn chứa dữ liệu enroll đã tải về: temp_dataset_dir/enroll/
        enroll_dir = os.path.join(temp_dataset_dir, "enroll")
        if not os.path.exists(enroll_dir):
            raise HTTPException(status_code=404,
                                detail=f"Thư mục enroll không tồn tại trong dataset của company {company_id}")

        # Với mỗi employee (mỗi folder con của enroll)
        for employee in os.listdir(enroll_dir):
            employee_folder = os.path.join(enroll_dir, employee)
            if not os.path.isdir(employee_folder):
                continue

            # Tạo folder lưu ảnh khuôn mặt đã crop cho employee
            cropped_folder = os.path.join(temp_dataset_dir, "cropped", employee)
            os.makedirs(cropped_folder, exist_ok=True)

            # Duyệt từng ảnh của employee
            for file in os.listdir(employee_folder):
                if file.lower().endswith(('.jpg', '.png')):
                    # Lấy Face ID từ tên file (loại bỏ extension)
                    face_id = os.path.splitext(file)[0]
                    image_path = os.path.join(employee_folder, file)
                    image = cv2.imread(image_path)
                    if image is None:
                        update_face_status(face_id, "Failed")
                        continue
                    results = yolo_model(image)
                    if not results or len(results) == 0:
                        update_face_status(face_id, "Failed")
                        continue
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
                    cropped_image_path = os.path.join(cropped_folder, file)
                    success = cv2.imwrite(cropped_image_path, face_crop)
                    if success:
                        # Nếu train (ở đây là detect & crop) thành công, cập nhật status là Active
                        update_face_status(face_id, "Active")
                    else:
                        update_face_status(face_id, "Failed")

            # Enroll nhân viên bằng các ảnh khuôn mặt đã crop
            recognizer.enroll_multiple(employee, cropped_folder, incremental=False)

        # Sau khi enroll hết các nhân viên, lưu toàn bộ employee_db dưới dạng file pickle
        model_file_path = os.path.join(temp_dataset_dir, f"{company_id}_model.pkl")
        with open(model_file_path, "wb") as f:
            pickle.dump(recognizer.employee_db, f)

        # Upload file model lên Azure Blob Storage
        model_blob_name = f"{company_id}_model.pkl"
        model_blob_client = blob_service_client.get_blob_client(container=MODEL_CONTAINER, blob=model_blob_name)
        with open(model_file_path, "rb") as data:
            model_blob_client.upload_blob(data, overwrite=True)

        return {"detail": f"Model cho company {company_id} đã được train và upload thành công"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dataset_dir)

def update_face_status(face_id, status):
    """
    Gọi API cập nhật trạng thái của face theo face_id.
    status: chuỗi "Active" hoặc "Failed"
    """
    api_url = f"https://localhost:7016/api/employee-faces/{face_id}/status"
    payload = {"status": status}
    try:
        response = requests.put(api_url, json=payload, verify=False)
        if response.status_code == 200:
            print(f"Face {face_id} updated to {status} successfully.")
        else:
            print(f"Failed to update face {face_id}: {response.text}")
    except Exception as e:
        print(f"Exception when updating face {face_id}: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
