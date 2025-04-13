import os
import cv2
import numpy as np
import torch
import logging
from facenet_pytorch import InceptionResnetV1
from keras.src.legacy.preprocessing.image import ImageDataGenerator
from torchvision import transforms
from PIL import Image

# Setup logging
logger = logging.getLogger("facenet_recognizer")
logging.basicConfig(level=logging.INFO)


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
        logger.info(f"Using device: {self.device} for FaceNet")

        # Khởi tạo model FaceNet pretrained
        try:
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            logger.info("FaceNet model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading FaceNet model: {e}")
            raise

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
        logger.info("FaceNetRecognizer initialized with parameters: " +
                    f"threshold={threshold}, use_augmentation={use_augmentation}, " +
                    f"occlusion_probability={occlusion_probability}, occlusion_ratio={occlusion_ratio}")

    def enroll_multiple(self, employee_name, folder_path, incremental=False, augment_times=1):
        """
        Enroll multiple images of an employee with detailed error reporting.
        Returns: (success, message) tuple where success is a boolean and message contains details
        """
        embeddings = []
        processed_images = 0
        failed_images = 0

        # Check if folder exists
        if not os.path.exists(folder_path):
            error_msg = f"Folder not found: {folder_path}"
            logger.error(error_msg)
            return False, error_msg

        # Check if folder has any images
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png'))]
        if not image_files:
            error_msg = f"No image files found in {folder_path}"
            logger.error(error_msg)
            return False, error_msg

        logger.info(f"Starting enrollment for {employee_name} with {len(image_files)} images")

        for file in image_files:
            try:
                image_path = os.path.join(folder_path, file)
                image = cv2.imread(image_path)
                if image is None:
                    logger.warning(f"Could not read image: {image_path}")
                    failed_images += 1
                    continue

                processed_images += 1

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
                        try:
                            with torch.no_grad():
                                embedding = self.model(aug_tensor).cpu().numpy()[0]
                            embeddings.append(embedding)
                        except Exception as e:
                            logger.error(f"Error generating embedding for augmented image {file}: {e}")
                else:
                    # Không dùng augmentation: sử dụng pipeline cơ bản
                    try:
                        pil_img = Image.fromarray(image_resized)
                        img_tensor = self.base_transforms(pil_img).unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            embedding = self.model(img_tensor).cpu().numpy()[0]
                        embeddings.append(embedding)
                    except Exception as e:
                        logger.error(f"Error generating embedding for image {file}: {e}")
                        failed_images += 1

            except Exception as e:
                logger.error(f"Error processing image {file}: {e}")
                failed_images += 1
                continue

        if len(embeddings) == 0:
            error_msg = f"Failed to enroll {employee_name}: no valid face embeddings generated. Processed: {processed_images}, Failed: {failed_images}"
            logger.error(error_msg)
            return False, error_msg

        try:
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
                success_msg = f"Incrementally enrolled {employee_name}: added {new_count} embeddings (from {processed_images} images). Total embeddings: {combined_count}"
                logger.info(success_msg)
            else:
                self.employee_db[employee_name] = {
                    "embedding": new_avg_embedding,
                    "count": new_count
                }
                success_msg = f"Successfully enrolled {employee_name} with {new_count} embeddings from {processed_images} images"
                logger.info(success_msg)

            return True, success_msg

        except Exception as e:
            error_msg = f"Error during enrollment for {employee_name}: {e}"
            logger.error(error_msg)
            return False, error_msg