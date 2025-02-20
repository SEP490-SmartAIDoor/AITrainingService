# dataset/dataset_loader.py

import os

class DatasetLoader:
    def __init__(self, images_path, annotations_path):
        self.images_path = images_path
        self.annotations_path = annotations_path

    def load_data(self):
        # Ví dụ đơn giản: lấy danh sách tên file ảnh trong folder
        if not os.path.exists(self.images_path):
            raise FileNotFoundError(f"Folder {self.images_path} không tồn tại.")

        train_data = os.listdir(self.images_path)  # List tên file ảnh
        val_data = []  # Cho demo, để trống; có thể phân tách dữ liệu sau này

        return train_data, val_data
