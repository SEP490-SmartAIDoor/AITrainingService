# config.py

# Ngưỡng cosine similarity cho nhận diện (có thể điều chỉnh)
FACENET = {
    "threshold": 0.7,  # Giá trị mẫu, bạn có thể hiệu chỉnh dựa trên dữ liệu của mình
}

# Đường dẫn thư mục chứa ảnh enroll và test
ENROLL_DIR = './dataset/enroll'
TEST_DIR = './dataset/test'

# Cấu hình cho Azure Blob Storage
AZURE = {
    "connection_string": "DefaultEndpointsProtocol=https;AccountName=smartaidoor;AccountKey=Pt+/EtH5woQSRxDbme44oj6eDzS5B/hF8W8c4IZTMtuHLTNAYbXI6ehq0rs9xpbvljHB/I5EPQmO+AStvVO0XQ==;EndpointSuffix=core.windows.net",
    "model_container": "base-model",
    "dataset_container": "training-images"
}

RABBITMQ = {
    "host": "smartaidoor.pro.vn",
    "port": 5672,
    "username": "admin",
    "password": "admin123",
    "train_queue": "ai_training_requests",
    "notify_queue": "client_notify_queue"
}

API_CONFIG = {
    "base_url": "https://b567-42-119-148-1.ngrok-free.app/api",
    "verify_ssl": True  # Set to True in production with proper SSL certificates
}
