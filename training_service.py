import asyncio
import json
import logging
import os
import pickle
import shutil
import tempfile
import threading
import time
import cv2
import uvicorn
import pika
from fastapi import FastAPI
from contextlib import asynccontextmanager
from azure.storage.blob import BlobServiceClient
from ultralytics import YOLO
from config import AZURE, FACENET, RABBITMQ
from models.facenet_recognizer import FaceNetRecognizer
from pika.exceptions import AMQPConnectionError, ChannelClosedByBroker, ConnectionClosedByBroker
import queue

# Azure config
AZURE_CONNECTION_STRING = AZURE["connection_string"]
MODEL_CONTAINER = AZURE["model_container"]
DATASET_CONTAINER = AZURE["dataset_container"]
blob_service_client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)

# Logging
logger = logging.getLogger("train_service")
logging.basicConfig(level=logging.INFO)

# Globals
main_event_loop = None
training_queue = asyncio.Queue()
MAX_CONCURRENT_TRAININGS = 2
TRAINING_TIMEOUT = 30 * 60
training_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TRAININGS)
active_trainings = {}
active_trainings_lock = threading.Lock()

# RabbitMQ connection setup
RABBITMQ_RECONNECT_DELAY = 10  # seconds
RABBITMQ_MAX_RETRIES = 30  # max number of retries before giving up
TRAIN_QUEUE = RABBITMQ["train_queue"]
NOTIFY_QUEUE = RABBITMQ["notify_queue"]

# Message backup queue for when RabbitMQ is down
message_backup_queue = queue.Queue()

# RabbitMQ connection state
rabbit_connection = None
rabbit_channel = None
rabbitmq_connected = False
rabbitmq_lock = threading.Lock()


def get_rabbitmq_connection():
    """Create and return a new RabbitMQ connection with retry logic"""
    global rabbit_connection, rabbit_channel, rabbitmq_connected

    rabbit_credentials = pika.PlainCredentials(RABBITMQ["username"], RABBITMQ["password"])
    rabbit_parameters = pika.ConnectionParameters(
        host=RABBITMQ["host"],
        port=RABBITMQ["port"],
        credentials=rabbit_credentials,
        heartbeat=30,  # Add heartbeat to detect connection drops
        blocked_connection_timeout=300,
        connection_attempts=3,
        retry_delay=2
    )

    retries = 0
    while retries < RABBITMQ_MAX_RETRIES:
        try:
            logger.info(f"Attempting to connect to RabbitMQ (attempt {retries + 1}/{RABBITMQ_MAX_RETRIES})")
            connection = pika.BlockingConnection(rabbit_parameters)
            channel = connection.channel()

            # Declare queues
            channel.queue_declare(queue=TRAIN_QUEUE, durable=True)
            channel.queue_declare(queue=NOTIFY_QUEUE, durable=True)
            channel.basic_qos(prefetch_count=1)

            logger.info("Successfully connected to RabbitMQ")
            rabbitmq_connected = True
            return connection, channel

        except (AMQPConnectionError, ConnectionError) as e:
            retries += 1
            logger.warning(f"Failed to connect to RabbitMQ: {e}. Retrying in {RABBITMQ_RECONNECT_DELAY} seconds...")
            time.sleep(RABBITMQ_RECONNECT_DELAY)

    logger.error(f"Failed to connect to RabbitMQ after {RABBITMQ_MAX_RETRIES} attempts")
    rabbitmq_connected = False
    return None, None


def setup_rabbitmq_connection():
    """Setup RabbitMQ connection and return connection and channel"""
    global rabbit_connection, rabbit_channel, rabbitmq_connected

    with rabbitmq_lock:
        # Close existing connection if it exists
        if rabbit_connection and rabbit_connection.is_open:
            try:
                rabbit_connection.close()
            except Exception:
                pass

        rabbit_connection, rabbit_channel = get_rabbitmq_connection()

    return rabbit_connection, rabbit_channel


def check_rabbitmq_connection():
    """Check if RabbitMQ connection is still alive and reconnect if needed"""
    global rabbit_connection, rabbit_channel, rabbitmq_connected

    with rabbitmq_lock:
        if not rabbit_connection or not rabbit_connection.is_open:
            logger.warning("RabbitMQ connection is closed, attempting to reconnect")
            rabbit_connection, rabbit_channel = get_rabbitmq_connection()
            if rabbit_connection and rabbit_channel:
                # Reestablish consumer
                setup_rabbitmq_consumer()
                # Process any backed up messages
                process_backup_queue()
                rabbitmq_connected = True
                return True
            else:
                rabbitmq_connected = False
                return False

        try:
            # Check connection is still valid
            rabbit_connection.process_data_events(time_limit=0)
            rabbitmq_connected = True
            return True
        except Exception as e:
            logger.warning(f"Error checking RabbitMQ connection: {e}")

            # Close the current connection if it exists
            try:
                if rabbit_connection and rabbit_connection.is_open:
                    rabbit_connection.close()
            except Exception:
                pass

            # Try to reconnect
            rabbit_connection, rabbit_channel = get_rabbitmq_connection()
            if rabbit_connection and rabbit_channel:
                # Reestablish consumer
                setup_rabbitmq_consumer()
                # Process any backed up messages
                process_backup_queue()
                rabbitmq_connected = True
                return True
            else:
                rabbitmq_connected = False
                return False


def process_backup_queue():
    """Process any messages that were backed up while RabbitMQ was down"""
    global message_backup_queue

    if not rabbit_channel or not rabbit_connection or not rabbit_connection.is_open:
        return

    logger.info(f"Processing backup queue ({message_backup_queue.qsize()} messages)")
    while not message_backup_queue.empty():
        try:
            queue_name, message = message_backup_queue.get_nowait()
            rabbit_channel.basic_publish(
                exchange="",
                routing_key=queue_name,
                body=message,
                properties=pika.BasicProperties(delivery_mode=2)  # Make message persistent
            )
            logger.info(f"Published backed up message to {queue_name}")
        except queue.Empty:
            break
        except Exception as e:
            logger.error(f"Error publishing backed up message: {e}")
            # Put the message back in the queue for retry later
            message_backup_queue.put((queue_name, message))
            break


def setup_rabbitmq_consumer():
    """Setup RabbitMQ consumer with the callback"""
    if not rabbit_channel:
        logger.warning("Cannot setup consumer: No RabbitMQ channel available")
        return False

    try:
        rabbit_channel.basic_consume(queue=TRAIN_QUEUE, on_message_callback=callback)
        logger.info("RabbitMQ consumer setup successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to setup RabbitMQ consumer: {e}")
        return False


def start_rabbitmq_consumer():
    """Start consuming messages from RabbitMQ with reconnection logic"""
    global rabbit_connection, rabbit_channel

    logger.info("[RabbitMQ] Consumer thread started")
    consecutive_failures = 0

    while True:
        try:
            if not rabbit_connection or not rabbit_channel:
                logger.info("No RabbitMQ connection, attempting to connect...")
                rabbit_connection, rabbit_channel = setup_rabbitmq_connection()
                if not rabbit_connection or not rabbit_channel:
                    # Không thể kết nối, chờ và thử lại
                    consecutive_failures += 1
                    wait_time = min(60, RABBITMQ_RECONNECT_DELAY * consecutive_failures)
                    logger.warning(f"Failed to connect to RabbitMQ, waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    continue
                else:
                    consecutive_failures = 0  # Reset đếm thất bại

            # Thiết lập consumer
            if not setup_rabbitmq_consumer():
                logger.warning("Failed to setup RabbitMQ consumer, retrying...")
                time.sleep(RABBITMQ_RECONNECT_DELAY)
                continue

            logger.info("[RabbitMQ] Starting to consume messages")
            # Bắt đầu tiêu thụ tin nhắn (hàm này chỉ return khi có lỗi hoặc kết nối bị đóng)
            rabbit_channel.start_consuming()

        except (AMQPConnectionError, ConnectionClosedByBroker, ChannelClosedByBroker) as e:
            logger.warning(f"RabbitMQ connection lost: {str(e)}")

            # Đóng kết nối hiện tại nếu còn mở
            try:
                if rabbit_connection and rabbit_connection.is_open:
                    rabbit_connection.close()
            except Exception:
                pass

            # Reset các biến kết nối
            rabbit_connection = None
            rabbit_channel = None

            # Tăng số lần thất bại và chờ trước khi thử lại
            consecutive_failures += 1
            wait_time = min(60, RABBITMQ_RECONNECT_DELAY * (2 ** consecutive_failures))  # Thử backoff theo cấp số nhân
            logger.info(f"Waiting {wait_time} seconds before reconnecting to RabbitMQ...")
            time.sleep(wait_time)

        except Exception as e:
            logger.error(f"Unexpected error in RabbitMQ consumer: {str(e)}")
            consecutive_failures += 1
            wait_time = min(60, RABBITMQ_RECONNECT_DELAY * consecutive_failures)
            time.sleep(wait_time)

            # Reset kết nối để thử lại từ đầu
            try:
                if rabbit_connection and rabbit_connection.is_open:
                    rabbit_connection.close()
            except Exception:
                pass
            rabbit_connection = None
            rabbit_channel = None


def send_message_to_rabbitmq(queue_name, message_body):
    """Send a message to RabbitMQ with retry logic and backup queue"""
    global rabbit_connection, rabbit_channel, rabbitmq_connected

    # Convert message to JSON string if it's a dict
    if isinstance(message_body, dict):
        message_body = json.dumps(message_body).encode("utf-8")
    elif isinstance(message_body, str):
        message_body = message_body.encode("utf-8")

    # Check connection and try to reconnect if needed
    with rabbitmq_lock:
        connection_ok = check_rabbitmq_connection()

        if not connection_ok:
            # Backup the message for later delivery
            logger.warning(f"RabbitMQ not available, backing up message to {queue_name}")
            message_backup_queue.put((queue_name, message_body))
            return False

        try:
            # Ensure queue exists
            rabbit_channel.queue_declare(queue=queue_name, durable=True)

            # Publish message
            rabbit_channel.basic_publish(
                exchange="",
                routing_key=queue_name,
                body=message_body,
                properties=pika.BasicProperties(delivery_mode=2)  # Make message persistent
            )
            logger.info(f"Message sent to {queue_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to send message to RabbitMQ: {e}")
            # Backup the message for later delivery
            message_backup_queue.put((queue_name, message_body))
            return False


# Callback for processing RabbitMQ messages
def callback(ch, method, properties, body):
    try:
        data = json.loads(body.decode())
        company_id = data.get("CompanyId")
        model_id = data.get("ModelId", f"model_{int(time.time())}")
        model_version = data.get("ModelVersion", "1.0")

        logger.info(f"[RabbitMQ] Received training request for company {company_id}, model {model_id}")
        asyncio.run_coroutine_threadsafe(
            training_queue.put((company_id, model_version, model_id)), main_event_loop
        )
        ch.basic_ack(delivery_tag=method.delivery_tag)
    except Exception as e:
        logger.error(f"[RabbitMQ] Error handling message: {e}")
        ch.basic_nack(delivery_tag=method.delivery_tag)


def send_training_result(company_id, model_id, model_version, model_path, metrics, total_faces, total_employees,
                         partially_failed=False, failed_employees=None):
    """Send training result to RabbitMQ with retry logic and detailed information about partially failed trainings"""
    try:
        result = {
            "ModelId": model_id,
            "ModelVersion": model_version,
            "ModelPath": model_path,
            "Metrics": json.dumps(metrics),  # serialize dict thành string
            "TotalFacesCount": total_faces,
            "TotalEmployeesCount": total_employees,
            "FaceResults": []  # optional
        }

        if partially_failed:
            result["PartiallyFailed"] = True
            if failed_employees:
                result["FailedEmployees"] = failed_employees

        message = {
            "CompanyId": company_id,
            "Result": result
        }

        success = send_message_to_rabbitmq(NOTIFY_QUEUE, message)
        if success:
            logger.info(f"[RabbitMQ] Sent training result for company {company_id}")
        else:
            logger.warning(f"[RabbitMQ] Training result for company {company_id} backed up for later delivery")
    except Exception as e:
        logger.error(f"[RabbitMQ] Failed to send result: {str(e)}")


def send_training_error(company_id, error_message, failed_employees=None, error_type=None):
    """Send training error to RabbitMQ with retry logic and detailed information"""
    try:
        # Convert string company_id to Guid format if needed
        if isinstance(company_id, str):
            company_id = company_id

        error_details = {
            "message": error_message,
            "timestamp": time.time(),
            "error_type": error_type or "face_detection_error" if "face" in error_message.lower() else "training_error"
        }

        if failed_employees:
            error_details["failed_employees"] = failed_employees

        # Format error message as expected by CompanyAIService.HandleTrainingErrorAsync
        message = {
            "CompanyId": company_id,
            "Result": {
                "Error": error_message,
                "ErrorDetails": error_details,
                "Status": "failed"
            }
        }

        success = send_message_to_rabbitmq(NOTIFY_QUEUE, message)
        if success:
            logger.error(f"[RabbitMQ] Sent training error for company {company_id}: {error_message}")
        else:
            logger.warning(f"[RabbitMQ] Training error for company {company_id} backed up for later delivery")
    except Exception as e:
        logger.error(f"[RabbitMQ] Failed to send error message: {str(e)}")


# Background task to periodically check RabbitMQ connection and process backup queue
async def monitor_rabbitmq_connection():
    """Periodic task to check RabbitMQ connection and process backup queue"""
    while True:
        await asyncio.sleep(30)  # Check every 30 seconds
        with rabbitmq_lock:
            if check_rabbitmq_connection() and not message_backup_queue.empty():
                process_backup_queue()


# Training logic
async def process_training_queue():
    while True:
        company_id, model_version, model_id = await training_queue.get()
        async with training_semaphore:
            logger.info(f"🔧 Training started for company {company_id}")
            task = asyncio.create_task(train_model_for_company(company_id, model_version, model_id))
            with active_trainings_lock:
                active_trainings[company_id] = {"task": task, "start_time": time.time()}
            await task
            with active_trainings_lock:
                active_trainings.pop(company_id, None)
            training_queue.task_done()


async def monitor_training_timeouts():
    while True:
        await asyncio.sleep(10)
        current_time = time.time()
        with active_trainings_lock:
            for company_id, info in list(active_trainings.items()):
                if current_time - info["start_time"] > TRAINING_TIMEOUT:
                    logger.warning(f"⏰ Timeout: Cancelling training for {company_id}")
                    task = info["task"]
                    if task and not task.done():
                        task.cancel()
                    active_trainings.pop(company_id, None)
                    # Send timeout error to RabbitMQ
                    send_training_error(company_id, "Training timed out after 30 minutes", error_type="timeout_error")


async def train_model_for_company(company_id: str, model_version="1.0", model_id=None):
    temp_dataset_dir = None
    try:
        if not model_id:
            model_id = f"model_{int(time.time())}"
        dataset_prefix = f"{company_id}/enroll/"
        container_client = blob_service_client.get_container_client(DATASET_CONTAINER)
        blobs = list(container_client.list_blobs(name_starts_with=dataset_prefix))
        if not blobs:
            raise Exception(f"Dataset not found in blob storage for company {company_id}")

        temp_dataset_dir = tempfile.mkdtemp(prefix=f"dataset_{company_id}_")
        logger.info(f"Created temp directory {temp_dataset_dir} for company {company_id}")

        # Download dataset files
        for blob in blobs:
            rel_path = os.path.relpath(blob.name, start=f"{company_id}/")
            file_path = os.path.join(temp_dataset_dir, rel_path)
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, "wb") as f:
                f.write(container_client.get_blob_client(blob).download_blob().readall())

        logger.info(f"Downloaded dataset for company {company_id}")

        # Initialize face detection model
        yolo = YOLO("yolov8n-face.pt")
        # Initialize face recognition model
        recognizer = FaceNetRecognizer(threshold=FACENET["threshold"], use_augmentation=True)

        # Process each employee's directory
        enroll_dir = os.path.join(temp_dataset_dir, "enroll")
        if not os.path.exists(enroll_dir):
            raise Exception(f"Enroll directory not found at {enroll_dir}")

        # Track employees with failed face detection
        failed_employees = []
        successful_employees = []
        total_faces_detected = 0

        # Process each employee
        for emp in os.listdir(enroll_dir):
            emp_dir = os.path.join(enroll_dir, emp)
            if not os.path.isdir(emp_dir):
                continue

            cropped = os.path.join(temp_dataset_dir, "cropped", emp)
            os.makedirs(cropped, exist_ok=True)

            faces_detected = 0
            for img in os.listdir(emp_dir):
                if img.lower().endswith(('.jpg', '.png')):
                    img_path = os.path.join(emp_dir, img)
                    try:
                        image = cv2.imread(img_path)
                        if image is None:
                            logger.warning(f"Could not read image {img_path}")
                            continue

                        # Detect faces using YOLO
                        results = yolo(image)
                        boxes = results[0].boxes.xyxy

                        if len(boxes) > 0:
                            x1, y1, x2, y2 = boxes[0].cpu().numpy().astype(int)
                            face_crop = image[y1:y2, x1:x2]
                            output_path = os.path.join(cropped, img)
                            cv2.imwrite(output_path, face_crop)
                            faces_detected += 1
                            total_faces_detected += 1
                    except Exception as e:
                        logger.error(f"Error processing image {img_path}: {e}")

            if faces_detected == 0:
                failed_employees.append(emp)
                logger.warning(f"No faces detected for employee {emp} in company {company_id}")
                continue

            # Attempt to enroll the employee
            success, message = recognizer.enroll_multiple(emp, cropped, incremental=False)
            if success:
                successful_employees.append(emp)
                logger.info(f"Successfully enrolled employee {emp} for company {company_id}: {message}")
            else:
                if emp not in failed_employees:
                    failed_employees.append(emp)
                logger.error(f"Failed to enroll employee {emp} for company {company_id}: {message}")

        # Check if we have any successfully enrolled employees
        if not successful_employees:
            error_message = "No employees could be enrolled - no valid faces detected"
            logger.error(f"Training failed for company {company_id}: {error_message}")
            send_training_error(
                company_id=company_id,
                error_message=error_message,
                failed_employees=failed_employees,
                error_type="face_detection_error"
            )
            return

        # Save the model
        logger.info(f"Saving model for company {company_id} with {len(successful_employees)} employees")
        model_file_path = os.path.join(temp_dataset_dir, f"{model_id}_model.pkl")
        with open(model_file_path, "wb") as f:
            pickle.dump(recognizer.employee_db, f)

        # Upload the model to Azure Blob Storage
        blob_model_client = blob_service_client.get_blob_client(
            container=MODEL_CONTAINER,
            blob=f"{company_id}/{model_id}_model.pkl"
        )
        with open(model_file_path, "rb") as f:
            blob_model_client.upload_blob(f, overwrite=True)

        logger.info(f"Model uploaded for company {company_id}")

        # Calculate simple metrics
        total_enrolled = len(successful_employees)
        total_employees = total_enrolled + len(failed_employees)
        success_rate = total_enrolled / total_employees if total_employees > 0 else 0

        # Prepare metrics
        metrics = {
            "success_rate": success_rate,
            "successful_enrollments": total_enrolled,
            "failed_enrollments": len(failed_employees),
            "total_faces_detected": total_faces_detected
        }

        # Send notification of partial or full success
        if failed_employees:
            logger.warning(
                f"Partial training success for company {company_id}: {len(failed_employees)} employees failed")
            send_training_result(
                company_id=company_id,
                model_id=model_id,
                model_version=model_version,
                model_path=f"{company_id}/{model_id}_model.pkl",
                metrics=metrics,
                total_faces=total_faces_detected,
                total_employees=total_enrolled,
                partially_failed=True,
                failed_employees=failed_employees
            )
        else:
            logger.info(f"Training completed successfully for company {company_id}")
            send_training_result(
                company_id=company_id,
                model_id=model_id,
                model_version=model_version,
                model_path=f"{company_id}/{model_id}_model.pkl",
                metrics=metrics,
                total_faces=total_faces_detected,
                total_employees=total_enrolled
            )

    except Exception as e:
        logger.error(f"Training failed for {company_id}: {e}")
        send_training_error(company_id, str(e))
    finally:
        if temp_dataset_dir and os.path.exists(temp_dataset_dir):
            shutil.rmtree(temp_dataset_dir)


# FastAPI app
@asynccontextmanager
async def lifespan(app: FastAPI):
    global main_event_loop
    main_event_loop = asyncio.get_event_loop()

    # Initial RabbitMQ connection setup
    setup_rabbitmq_connection()

    # Start the RabbitMQ consumer in a background thread
    threading.Thread(target=start_rabbitmq_consumer, daemon=True).start()

    # Start the background tasks
    asyncio.create_task(process_training_queue())
    asyncio.create_task(monitor_training_timeouts())
    asyncio.create_task(monitor_rabbitmq_connection())

    yield

    # Cleanup on shutdown
    if rabbit_connection and rabbit_connection.is_open:
        try:
            rabbit_connection.close()
        except Exception as e:
            logger.error(f"Error closing RabbitMQ connection: {e}")


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    rabbitmq_status = "connected" if check_rabbitmq_connection() else "disconnected"
    backup_queue_size = message_backup_queue.qsize()

    with active_trainings_lock:
        return {
            "status": "ok",
            "active_jobs": list(active_trainings.keys()),
            "queue_size": training_queue.qsize(),
            "rabbitmq_status": rabbitmq_status,
            "backup_queue_size": backup_queue_size
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)