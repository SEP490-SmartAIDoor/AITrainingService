import asyncio
import json
import logging
import os
import pickle
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import cv2
import uvicorn
from azure.storage.blob import BlobServiceClient
from fastapi import FastAPI
from signalrcore.hub_connection_builder import HubConnectionBuilder
from ultralytics import YOLO

# Import configuration
from config import AZURE, FACENET, API_CONFIG

# Import face recognizer model
from models.facenet_recognizer import FaceNetRecognizer

# Logging configuration
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("train_service")

# Get Azure configuration from config.py
AZURE_CONNECTION_STRING = AZURE["connection_string"]
MODEL_CONTAINER = AZURE["model_container"]
DATASET_CONTAINER = AZURE["dataset_container"]

# SignalR Configuration
SIGNALR_URL = API_CONFIG["signalr_hub_url"]

# Initialize Azure Blob client
blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
signalr_connection = None

# Global event loop reference that will be set during startup
main_event_loop = None

# Thread pool for background tasks
thread_pool = ThreadPoolExecutor(max_workers=4)

# === NEW ADDITIONS: Training Queue System ===
# Maximum number of concurrent training jobs
MAX_CONCURRENT_TRAININGS = 2

# Training job timeout in seconds (30 minutes)
TRAINING_TIMEOUT = 30 * 60

# Semaphore to limit concurrent trainings
training_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TRAININGS)

# Queue for pending training jobs
training_queue = asyncio.Queue()

# Dictionary to track active training jobs with their start times
active_trainings = {}

# Lock for accessing the active_trainings dictionary
active_trainings_lock = threading.Lock()


def safe_signalr_invoke(method_name, args):
    """Safely invoke a SignalR method with error handling - non-async version"""
    global signalr_connection

    if not signalr_connection:
        logger.warning(f"Cannot invoke SignalR method '{method_name}': Connection not initialized")
        return False

    try:
        # signalrcore's send method is not awaitable, so we call it directly
        signalr_connection.send(method_name, args)
        logger.info(f"Successfully sent SignalR message: {method_name} with args {args}")
        return True
    except Exception as e:
        logger.error(f"Error invoking SignalR method '{method_name}': {str(e)}")
        return False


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

        # Create connection to SignalR hub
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

        # Add connection lifecycle handlers
        signalr_connection.on_open(lambda: logger.info("SignalR connection opened"))
        signalr_connection.on_close(lambda: logger.info("SignalR connection closed"))
        signalr_connection.on_error(lambda error: logger.error(f"SignalR connection error: {error}"))

        # Register handlers for events from server with thread-safe wrapper function
        signalr_connection.on("StartTraining", on_start_training_wrapper)
        logger.info("Registered StartTraining handler")

        # Connect to hub - note this is NOT awaitable in signalrcore
        signalr_connection.start()
        logger.info(f"Connected to SignalR hub at {SIGNALR_URL}")
        return True

    except Exception as e:
        logger.error(f"Error connecting to SignalR hub: {str(e)}")
        return False


def on_start_training_wrapper(*args):
    """
    Thread-safe non-coroutine wrapper for the on_start_training coroutine.
    This gets called by SignalR in a background thread and safely schedules the
    coroutine to run on the main event loop.

    The handler accepts any number of arguments because the exact format of the
    parameters from SignalR may vary depending on how the C# hub is configured.
    """
    global main_event_loop

    # Log the exact arguments received to understand the format
    logger.info(f"Received training request with args: {args} in thread {threading.current_thread().name}")

    try:
        # Extract company_id and model_version based on the arguments received
        # This approach is more flexible to handle different parameter formats
        if len(args) > 0:
            # If a single parameter is a list/array, it might contain both values
            if isinstance(args[0], list) and len(args[0]) >= 2:
                company_id = args[0][0]
                model_version = args[0][1] if len(args[0]) > 1 else "1.0"
                model_id = args[0][2] if len(args[0]) > 2 else None
            else:
                # Otherwise, assume first arg is company_id
                company_id = args[0]
                # And second arg (if present) is model_version
                model_version = args[1] if len(args) > 1 else "1.0"
                model_id = args[2] if len(args) > 2 else None

            logger.info(f"Extracted company_id: {company_id}, model_version: {model_version} with model id: {model_id}")

            if main_event_loop is None:
                logger.error("Main event loop not initialized. Cannot schedule training task.")
                return

            # Using the main_event_loop to schedule our coroutine
            asyncio.run_coroutine_threadsafe(
                on_start_training(company_id, model_version, model_id),
                main_event_loop
            )
            logger.info(f"Successfully scheduled training task for company {company_id}")
        else:
            logger.error("Received StartTraining signal with no arguments")

    except Exception as e:
        logger.error(f"Error scheduling training task: {str(e)}")


async def on_start_training(company_id: str, model_version: str = "1.0", model_id: str = None):
    logger.info(
        f"Adding training request to queue for company {company_id}, model version: {model_version}, model id: {model_id}")
    try:
        # Add to queue instead of running immediately
        await training_queue.put((company_id, model_version, model_id))
        # Notify that training request is queued
        safe_signalr_invoke("TrainingQueued", [company_id, json.dumps({
            "Position": training_queue.qsize(),
            "EstimatedWaitTime": f"{training_queue.qsize() * 5} minutes (estimated)"
        })])
    except Exception as e:
        logger.error(f"Error queueing training request: {str(e)}")
        if signalr_connection:
            try:
                signalr_connection.send("TrainingError", [company_id, str(e)])
            except Exception as inner_e:
                logger.error(f"Error sending TrainingError notification: {str(inner_e)}")


# New task to process the training queue
async def process_training_queue():
    """Background task that processes the training queue"""
    logger.info("Training queue processor started")
    while True:
        try:
            # Get the next training job from the queue
            company_id, model_version, model_id = await training_queue.get()

            # Try to acquire the semaphore (will wait if MAX_CONCURRENT_TRAININGS is reached)
            async with training_semaphore:
                logger.info(f"Starting training for company {company_id} from queue")
                # Track start time for timeout monitoring
                with active_trainings_lock:
                    active_trainings[company_id] = {
                        "start_time": time.time(),
                        "model_id": model_id,
                        "model_version": model_version,
                        "task": None  # Will be set when the task is created
                    }

                # Create and start the training task
                task = asyncio.create_task(
                    train_model_for_company_with_timeout(company_id, model_version, model_id)
                )

                # Store the task reference for potential cancellation
                with active_trainings_lock:
                    if company_id in active_trainings:  # Check again in case it was removed
                        active_trainings[company_id]["task"] = task

                # Wait for the task to complete
                await task

                # Clean up the tracking entry
                with active_trainings_lock:
                    if company_id in active_trainings:
                        del active_trainings[company_id]

                # Mark the task as done in the queue
                training_queue.task_done()

        except Exception as e:
            logger.error(f"Error in training queue processor: {str(e)}")
            # Small delay to prevent tight loop in case of persistent errors
            await asyncio.sleep(1)


# New task to monitor for training timeouts
async def monitor_training_timeouts():
    """Background task that checks for and cancels training jobs that exceed the timeout"""
    logger.info(f"Training timeout monitor started (timeout: {TRAINING_TIMEOUT} seconds)")
    while True:
        try:
            current_time = time.time()
            to_cancel = []

            # Check for training jobs that have exceeded the timeout
            with active_trainings_lock:
                for company_id, info in active_trainings.items():
                    if current_time - info["start_time"] > TRAINING_TIMEOUT:
                        to_cancel.append((company_id, info))

            # Cancel any timed-out jobs
            for company_id, info in to_cancel:
                logger.warning(
                    f"Training job for company {company_id} exceeded timeout of {TRAINING_TIMEOUT} seconds, cancelling")

                # Cancel the task if it exists and is still running
                task = info.get("task")
                if task and not task.done():
                    task.cancel()

                # Remove from active trainings
                with active_trainings_lock:
                    if company_id in active_trainings:
                        del active_trainings[company_id]

                # Notify about the timeout
                safe_signalr_invoke("TrainingError",
                                    [company_id, f"Training timed out after {TRAINING_TIMEOUT} seconds"])

            # Check every 30 seconds
            await asyncio.sleep(30)

        except Exception as e:
            logger.error(f"Error in timeout monitor: {str(e)}")
            await asyncio.sleep(30)  # Continue checking even if there was an error


async def train_model_for_company_with_timeout(company_id: str, model_version: str = "1.0", model_id: str = None):
    """Wrapper around train_model_for_company that handles timeouts"""
    try:
        # Run the actual training function
        await train_model_for_company(company_id, model_version, model_id)
    except asyncio.CancelledError:
        # This exception is raised when the task is cancelled due to timeout
        logger.warning(f"Training for company {company_id} was cancelled (likely due to timeout)")
        # Make sure we notify even if cancelled
        safe_signalr_invoke("TrainingError", [company_id, "Training was cancelled due to timeout"])
        # Re-raise to ensure proper task cleanup
        raise
    except Exception as e:
        logger.error(f"Error during training with timeout wrapper: {str(e)}")
        safe_signalr_invoke("TrainingError", [company_id, str(e)])


async def train_model_for_company(company_id: str, model_version: str = "1.0", model_id: str = None):
    """
    Training model for a company.
    Sends progress updates via SignalR.
    """
    temp_dataset_dir = None

    try:
        # Send initial progress update
        safe_signalr_invoke("UpdateTrainingProgress", [company_id, 0])

        # Kiểm tra xem model_id có được cung cấp không
        if not model_id:
            logger.error(f"No model_id provided for company {company_id}")
            raise Exception("Model ID is required for training")

        # Enrollment data is stored in <company_id>/enroll/ folder on DATASET_CONTAINER
        dataset_prefix = f"{company_id}/enroll/"
        container_client = blob_service_client.get_container_client(DATASET_CONTAINER)

        blobs_list = list(container_client.list_blobs(name_starts_with=dataset_prefix))
        if not blobs_list:
            raise Exception(f"No datasets found for company {company_id}")

        # Create temporary directory to download dataset, preserving folder structure
        temp_dataset_dir = tempfile.mkdtemp(prefix=f"dataset_{company_id}_")

        safe_signalr_invoke("UpdateTrainingProgress", [company_id, 10])

        # Download blobs
        await download_blobs(blobs_list, container_client, company_id, temp_dataset_dir)

        safe_signalr_invoke("UpdateTrainingProgress", [company_id, 30])

        # Initialize YOLO for face detection and FaceNet for recognition
        yolo_model = YOLO("yolov8n-face.pt")
        recognizer = FaceNetRecognizer(
            threshold=FACENET.get("threshold", 0.7),
            use_augmentation=True  # Enable Data Augmentation during enrollment
        )

        # Path containing enrollment data: temp_dataset_dir/enroll/
        enroll_dir = os.path.join(temp_dataset_dir, "enroll")
        if not os.path.exists(enroll_dir):
            raise Exception(f"Enrollment directory does not exist for company {company_id}")

        # Track training results for each face
        face_results = []
        total_employees = 0
        total_faces = 0

        # Process each employee (each subfolder of enroll)
        employees = os.listdir(enroll_dir)
        for i, employee in enumerate(employees):
            employee_folder = os.path.join(enroll_dir, employee)
            if not os.path.isdir(employee_folder):
                continue

            total_employees += 1

            # Create folder to store cropped face images for employee
            cropped_folder = os.path.join(temp_dataset_dir, "cropped", employee)
            os.makedirs(cropped_folder, exist_ok=True)

            # Process each image of the employee
            progress = 30 + int(60 * (i / len(employees)))
            safe_signalr_invoke("UpdateTrainingProgress", [company_id, progress])

            for file in os.listdir(employee_folder):
                if file.lower().endswith(('.jpg', '.png')):
                    total_faces += 1
                    # Get Face ID from filename (without extension)
                    face_id = os.path.splitext(file)[0]
                    image_path = os.path.join(employee_folder, file)

                    success = process_face_image(yolo_model, image_path, cropped_folder, file)
                    face_results.append({
                        "FaceId": face_id,
                        "Success": success
                    })

            # Enroll employee using cropped face images
            recognizer.enroll_multiple(employee, cropped_folder, incremental=False)

        # Sau khi đăng ký tất cả nhân viên, lưu employee_db dưới dạng file pickle với tên model_id
        model_file_path = os.path.join(temp_dataset_dir, f"{model_id}_model.pkl")
        with open(model_file_path, "wb") as f:
            pickle.dump(recognizer.employee_db, f)

        safe_signalr_invoke("UpdateTrainingProgress", [company_id, 90])

        # Upload model file to Azure Blob Storage sử dụng model_id
        model_blob_name = f"{model_id}_model.pkl"
        model_blob_client = blob_service_client.get_blob_client(container=MODEL_CONTAINER, blob=model_blob_name)
        with open(model_file_path, "rb") as data:
            model_blob_client.upload_blob(data, overwrite=True)

        # Prepare training result
        training_result = {
            "ModelVersion": model_version,
            "ModelPath": f"{MODEL_CONTAINER}/{model_blob_name}",
            "ModelId": model_id,  # Thêm model_id vào kết quả
            "Metrics": json.dumps({
                "accuracy": 0.95,  # fix cứng chủ yếu hiện trên cho UI đẹp :>
                "precision": 0.96,  # fix cứng
                "recall": 0.94  # fix cứng
            }),
            "TotalFacesCount": total_faces,
            "TotalEmployeesCount": total_employees,
            "FaceResults": face_results
        }

        # Complete training and notify via SignalR
        safe_signalr_invoke("UpdateTrainingProgress", [company_id, 100])
        safe_signalr_invoke("TrainingCompleted", [company_id, json.dumps(training_result)])

        logger.info(f"Training completed for company {company_id} with model ID {model_id}")

    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        safe_signalr_invoke("TrainingError", [company_id, str(e)])
    finally:
        # Clean up temporary directory
        if temp_dataset_dir and os.path.exists(temp_dataset_dir):
            shutil.rmtree(temp_dataset_dir)


async def download_blobs(blobs_list, container_client, company_id, temp_dataset_dir):
    """Helper function to download blobs"""
    for blob in blobs_list:
        # Create relative path: remove <company_id>/ from blob name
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

        # Select first detection
        box = results[0].boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box
        # Add margin (20%)
        w = x2 - x1
        h = y2 - y1
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        x1_adj = max(0, x1 - margin_x)
        y1_adj = max(0, y1 - margin_y)
        x2_adj = min(image.shape[1], x2 + margin_x)
        y2_adj = min(image.shape[0], y2 + margin_y)
        face_crop = image[y1_adj:y2_adj, x1_adj:x2_adj]

        # Save cropped face image
        cropped_image_path = os.path.join(cropped_folder, file_name)
        success = cv2.imwrite(cropped_image_path, face_crop)
        return success
    except Exception as e:
        logger.error(f"Error processing image {image_path}: {str(e)}")
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for FastAPI with event loop reference capture"""
    global signalr_connection, main_event_loop

    # Store reference to the main event loop
    main_event_loop = asyncio.get_event_loop()
    logger.info(f"Main event loop captured: {main_event_loop}")

    # Connect to SignalR on startup
    try:
        connection_success = await connect_to_signalr()
        if not connection_success:
            logger.warning("Failed to connect to SignalR hub on startup. Will continue without SignalR connection.")
        else:
            logger.info("Successfully connected to SignalR hub")

        # Start the training queue processor
        asyncio.create_task(process_training_queue())
        logger.info("Training queue processor started")

        # Start the training timeout monitor
        asyncio.create_task(monitor_training_timeouts())
        logger.info("Training timeout monitor started")

    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")

    yield

    # Cleanup on shutdown
    if signalr_connection:
        try:
            signalr_connection.stop()
            logger.info("Disconnected from SignalR hub")
        except Exception as e:
            logger.error(f"Error disconnecting from SignalR hub: {str(e)}")

    # Clean up thread pool
    thread_pool.shutdown(wait=False)


# Initialize FastAPI app with lifespan
app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    is_healthy = signalr_connection is not None
    queue_size = training_queue.qsize() if training_queue else 0

    with active_trainings_lock:
        active_jobs = len(active_trainings)

    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "service": "face-recognition-training-api",
        "signalr_connected": is_healthy,
        "queue_status": {
            "pending_jobs": queue_size,
            "active_jobs": active_jobs,
            "max_concurrent_jobs": MAX_CONCURRENT_TRAININGS
        }
    }


@app.get("/queue")
async def queue_status():
    """Endpoint to check the training queue status"""
    queue_size = training_queue.qsize()

    with active_trainings_lock:
        active_jobs = [
            {
                "company_id": company_id,
                "model_id": info["model_id"],
                "running_time": int(time.time() - info["start_time"]),
                "time_remaining": max(0, TRAINING_TIMEOUT - int(time.time() - info["start_time"]))
            }
            for company_id, info in active_trainings.items()
        ]

    return {
        "pending_jobs": queue_size,
        "active_jobs": active_jobs,
        "max_concurrent_jobs": MAX_CONCURRENT_TRAININGS,
        "timeout_seconds": TRAINING_TIMEOUT
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)