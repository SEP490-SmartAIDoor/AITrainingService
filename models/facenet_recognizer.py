# models/facenet_recognizer.py

import os
import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from keras.src.legacy.preprocessing.image import ImageDataGenerator
from torchvision import transforms
from PIL import Image


def apply_random_occlusion(image, occlusion_ratio=0.2):
    """
    Áp dụng occlusion ngẫu nhiên cho ảnh.
    image: numpy array có giá trị từ 0 đến 1 (float32).
    occlusion_ratio: tỷ lệ kích thước vùng che so với chiều rộng/chiều cao ảnh.
    Trả về ảnh sau khi áp dụng occlusion (vùng che được set về 0).
    """
    h, w, _ = image.shape
    occlusion_w = int(w * occlusion_ratio)
    occlusion_h = int(h * occlusion_ratio)

    if w - occlusion_w <= 0 or h - occlusion_h <= 0:
        return image

    x = np.random.randint(0, w - occlusion_w + 1)
    y = np.random.randint(0, h - occlusion_h + 1)

    image_occluded = image.copy()
    image_occluded[y:y + occlusion_h, x:x + occlusion_w, :] = 0  # set vùng occlusion về màu đen
    return image_occluded


class FaceNetRecognizer:
    def __init__(self, threshold=0.7, device=None, use_augmentation=False,
                 occlusion_probability=0.5, occlusion_ratio=0.2):
        """
        use_augmentation: True nếu muốn áp dụng data augmentation khi enroll.
        occlusion_probability: Xác suất áp dụng occlusion cho mỗi ảnh augment.
        occlusion_ratio: Tỷ lệ kích thước vùng occlusion so với kích thước ảnh.
        """
        self.threshold = threshold
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')

        # Khởi tạo model FaceNet pretrained
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # Pipeline chuẩn cho inference (hoặc enroll không augment)
        # FaceNet pretrained thường expect ảnh đầu vào được chuẩn hóa về khoảng [-1, 1],
        # do đó sử dụng Normalize(mean=[0.5,...], std=[0.5,...])
        self.base_transforms = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.use_augmentation = use_augmentation
        self.occlusion_probability = occlusion_probability
        self.occlusion_ratio = occlusion_ratio

        if self.use_augmentation:
            # Sử dụng ImageDataGenerator để tạo các biến đổi (không bao gồm occlusion)
            self.datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.1,
                height_shift_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest'
            )

        # Cơ sở dữ liệu embedding: { employee_name: {"embedding": np.array, "count": int} }
        self.employee_db = {}

    def enroll_multiple(self, employee_name, folder_path, incremental=False, augment_times=1):
        """
        Enroll một nhân viên từ nhiều ảnh trong folder_path.
        Nếu self.use_augmentation=True thì áp dụng ImageDataGenerator để tạo thêm dữ liệu
        và có khả năng áp dụng occlusion ngẫu nhiên.
        augment_times: Số lượng phiên bản augment được tạo ra từ mỗi ảnh gốc.
        Nếu incremental=True và nhân viên đã tồn tại, cập nhật embedding theo trung bình có trọng số.
        """
        embeddings = []
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.jpg', '.png')):
                image_path = os.path.join(folder_path, file)
                image = cv2.imread(image_path)
                if image is None:
                    continue

                # Chuyển đổi từ BGR sang RGB và resize về 160x160
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image_resized = cv2.resize(image_rgb, (160, 160))

                if self.use_augmentation:
                    # Chuẩn hóa ảnh về [0,1] cho ImageDataGenerator
                    img_array = image_resized.astype(np.float32) / 255.0

                    # Áp dụng occlusion ngẫu nhiên với xác suất occlusion_probability
                    if np.random.rand() < self.occlusion_probability:
                        img_array = apply_random_occlusion(img_array, occlusion_ratio=self.occlusion_ratio)

                    # Expand dims để tạo batch (shape: (1, 160, 160, 3))
                    img_batch = np.expand_dims(img_array, 0)

                    # Tạo nhiều phiên bản augment từ ảnh gốc
                    aug_iter = self.datagen.flow(img_batch, batch_size=1)
                    for _ in range(augment_times):
                        batch = next(aug_iter)
                        aug_image = batch[0]  # Kết quả có giá trị [0,1]
                        # Chuẩn hóa về [-1, 1] tương ứng với Normalize(mean=0.5, std=0.5)
                        aug_image = (aug_image - 0.5) / 0.5
                        # Chuyển đổi sang tensor (định dạng: C x H x W)
                        aug_tensor = torch.from_numpy(aug_image.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            embedding = self.model(aug_tensor).cpu().numpy()[0]
                        embeddings.append(embedding)
                else:
                    # Không dùng augmentation: sử dụng pipeline cơ bản
                    pil_img = Image.fromarray(image_resized)
                    img_tensor = self.base_transforms(pil_img).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        embedding = self.model(img_tensor).cpu().numpy()[0]
                    embeddings.append(embedding)

        if len(embeddings) == 0:
            print(f"Không enroll được {employee_name}: không phát hiện khuôn mặt nào.")
            return False

        new_avg_embedding = np.mean(embeddings, axis=0)
        new_count = len(embeddings)

        if incremental and employee_name in self.employee_db:
            old_data = self.employee_db[employee_name]
            old_embedding = old_data["embedding"]
            old_count = old_data["count"]
            combined_count = old_count + new_count
            combined_embedding = (old_embedding * old_count + new_avg_embedding * new_count) / combined_count
            self.employee_db[employee_name]["embedding"] = combined_embedding
            self.employee_db[employee_name]["count"] = combined_count
            print(f"Incrementally enrolled {employee_name}: thêm {new_count} ảnh. Tổng ảnh: {combined_count}")
        else:
            self.employee_db[employee_name] = {
                "embedding": new_avg_embedding,
                "count": new_count
            }
            print(f"Enroll thành công: {employee_name} với {new_count} ảnh")

        return True

    def recognize(self, face_image):
        """
        Nhận diện nhân viên từ ảnh khuôn mặt đã crop.
        Trả về: (employee_name, similarity) nếu similarity vượt ngưỡng, ngược lại (None, 0).
        """
        image_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        img_tensor = self.base_transforms(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model(img_tensor).cpu().numpy()[0]

        best_score = 0
        best_employee = None

        for employee, data in self.employee_db.items():
            db_emb = data["embedding"]
            sim = np.dot(embedding, db_emb) / (np.linalg.norm(embedding) * np.linalg.norm(db_emb))
            if sim > best_score and sim >= self.threshold:
                best_score = sim
                best_employee = employee

        return best_employee, best_score
