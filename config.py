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
    "connection_string": "DefaultEndpointsProtocol=https;AccountName=smartaidoorstorage;AccountKey=MeSoOOMFojWjdJTjY95LneG920DXrVe8GZtaSQnNKrtPn1bTGxWtx5kRILY5A4qfwFdTwyfvPoO7+AStgx5LIw==;EndpointSuffix=core.windows.net",
    "model_container": "base-model",
    "dataset_container": "training-images"
}

API_CONFIG = {
    "base_url": "https://smartaidoor-anh4b3dfb7e6hzdt.southeastasia-01.azurewebsites.net/api",
    "signalr_hub_url": "https://smartaidoor-anh4b3dfb7e6hzdt.southeastasia-01.azurewebsites.net/ai-training-hub",
    "verify_ssl": True  # Set to True in production with proper SSL certificates
}
