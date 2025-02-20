# main.py

import cv2
import os
import numpy as np
import torch
from collections import Counter

from keras.src.legacy.preprocessing.image import ImageDataGenerator
from ultralytics import YOLO
from models.facenet_recognizer import FaceNetRecognizer
from utils.logger import get_logger
import config

logger = get_logger(__name__)


def recognize_with_augmentation(face_crop, recognizer, augment_times=3):
    """
    Nhận diện khuôn mặt bằng cách tạo ra nhiều phiên bản augment của ảnh khuôn mặt đã crop,
    sau đó tính trung bình embedding của các phiên bản này và so sánh với cơ sở dữ liệu.
    """
    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (160, 160))

    face_norm = face_resized.astype(np.float32) / 255.0

    aug_gen = ImageDataGenerator(
        rotation_range=10,  # xoay ±10 độ
        width_shift_range=0.1,  # dịch chuyển ±10%
        height_shift_range=0.1,
        horizontal_flip=True  # lật ngang
    )

    face_batch = np.expand_dims(face_norm, axis=0)
    aug_iter = aug_gen.flow(face_batch, batch_size=1)

    embeddings = []
    for _ in range(augment_times):
        # Lấy một ảnh augment (giá trị pixel ở khoảng [0,1])
        aug_image = next(aug_iter)[0]
        # Chuẩn hóa về khoảng [-1,1] (để phù hợp với normalization của FaceNet pretrained)
        aug_image_norm = (aug_image - 0.5) / 0.5
        # Chuyển đổi sang tensor (định dạng: (1, 3, 160, 160))
        aug_tensor = torch.from_numpy(aug_image_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(recognizer.device)
        with torch.no_grad():
            emb = recognizer.model(aug_tensor).cpu().numpy()[0]
        embeddings.append(emb)

    # Tính trung bình embedding của các phiên bản augment
    avg_embedding = np.mean(embeddings, axis=0)

    # So sánh với các embedding trong cơ sở dữ liệu employee_db để xác định nhãn
    best_score = 0
    best_employee = None
    for employee, data in recognizer.employee_db.items():
        db_emb = data["embedding"]
        sim = np.dot(avg_embedding, db_emb) / (np.linalg.norm(avg_embedding) * np.linalg.norm(db_emb))
        if sim > best_score and sim >= recognizer.threshold:
            best_score = sim
            best_employee = employee
    return best_employee, best_score


def detect_and_recognize(image_path, yolo_model, recognizer, augment_recog=True, augment_times=3):
    """
    Phát hiện khuôn mặt trong ảnh, crop (với margin), và nhận diện.
    Nếu augment_recog=True, sẽ sử dụng data augmentation trên ảnh khuôn mặt crop để tăng tính robust.
    Trả về: (annotated_image, list of (x1, y1, x2, y2, employee, similarity))
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không thể đọc ảnh từ {image_path}")

    results = yolo_model(image)
    annotated_image = image.copy()
    all_results = []

    if not results or len(results) == 0:
        logger.info(f"[{image_path}] - Không phát hiện khuôn mặt nào.")
        return annotated_image, all_results

    for result in results:
        boxes = result.boxes
        for box in boxes:
            bbox = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = bbox

            # Thêm margin cho bounding box
            w = x2 - x1
            h = y2 - y1
            margin_x = int(w * 0.2)
            margin_y = int(h * 0.2)
            x1_adj = max(0, x1 - margin_x)
            y1_adj = max(0, y1 - margin_y)
            x2_adj = min(image.shape[1], x2 + margin_x)
            y2_adj = min(image.shape[0], y2 + margin_y)

            face_crop = image[y1_adj:y2_adj, x1_adj:x2_adj]
            try:
                if augment_recog:
                    employee, score = recognize_with_augmentation(face_crop, recognizer, augment_times=augment_times)
                else:
                    face_crop_resized = cv2.resize(face_crop, (160, 160))
                    employee, score = recognizer.recognize(face_crop_resized)
            except Exception as e:
                logger.error(f"Lỗi khi nhận diện khuôn mặt: {e}")
                continue

            all_results.append((x1_adj, y1_adj, x2_adj, y2_adj, employee, score))
            label = f"{employee if employee else 'Unknown'}: {score:.2f}"
            cv2.rectangle(annotated_image, (x1_adj, y1_adj), (x2_adj, y2_adj), (0, 255, 0), 2)
            cv2.putText(annotated_image, label, (x1_adj, y1_adj - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return annotated_image, all_results


def majority_vote(predictions):
    """
    Nhận đầu vào là danh sách các dự đoán (nhãn) và trả về nhãn có số phiếu nhiều nhất.
    """
    filtered = [p for p in predictions if p != "Unknown"]
    if not filtered:
        return "Unknown"
    vote = Counter(filtered)
    return vote.most_common(1)[0][0]


def test_accuracy(yolo_model, recognizer, augment_recog=True, augment_times=3):
    """
    Hàm kiểm tra độ chính xác của hệ thống trên dữ liệu test.
    Giả sử tên file test có định dạng: <EmployeeName>_xxx.jpg
    """
    test_dir = config.TEST_DIR
    test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png'))]
    total = 0
    correct = 0

    for file in test_files:
        image_path = os.path.join(test_dir, file)
        # Lấy ground truth từ tên file (phần trước dấu '_')
        true_label = file.split("_")[0]
        annotated_image, results = detect_and_recognize(
            image_path, yolo_model, recognizer,
            augment_recog=augment_recog, augment_times=augment_times
        )
        # Nếu có nhiều khuôn mặt, tổng hợp kết quả bằng majority vote
        predictions = [pred for (_, _, _, _, pred, _) in results]
        final_prediction = majority_vote(predictions)
        if final_prediction == true_label:
            correct += 1
        total += 1
        logger.info(f"File: {file} | True: {true_label} | Predicted: {final_prediction}")

    accuracy = (correct / total) * 100 if total > 0 else 0
    logger.info(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")


def main():
    # Các giá trị mặc định
    yolo_model_path = "yolov8n-face.pt"  # Đường dẫn tới YOLO model
    use_incremental = False  # Sử dụng incremental training hay không
    augment_recog = True  # Sử dụng augmentation cho nhận diện khuôn mặt
    augment_times = 3  # Số lượng phiên bản augment được tạo ra cho mỗi khuôn mặt

    logger.info("Khởi động ứng dụng nhận diện khuôn mặt sử dụng FaceNet và YOLO với voting...")

    # Tải YOLO model
    try:
        yolo_model = YOLO(yolo_model_path)
        logger.info(f"Đã tải YOLO model từ: {yolo_model_path}")
    except Exception as e:
        logger.error(f"Lỗi khi tải YOLO model: {e}")
        return

    # Khởi tạo FaceNet Recognizer (có thể bật augmentation khi enroll nếu cần)
    recognizer = FaceNetRecognizer(threshold=config.FACENET.get("threshold", 0.7), use_augmentation=False)

    # Enroll dữ liệu từ thư mục mặc định
    enroll_dir = config.ENROLL_DIR
    if not os.path.exists(enroll_dir):
        logger.error(f"Thư mục enroll không tồn tại: {enroll_dir}")
        return

    employee_dirs = [d for d in os.listdir(enroll_dir) if os.path.isdir(os.path.join(enroll_dir, d))]
    if not employee_dirs:
        logger.error("Không tìm thấy thư mục con của nhân viên trong thư mục enroll.")
        return

    for employee in employee_dirs:
        folder_path = os.path.join(enroll_dir, employee)
        recognizer.enroll_multiple(employee, folder_path, incremental=use_incremental)

    # Kiểm tra độ chính xác trên dữ liệu test
    test_accuracy(yolo_model, recognizer, augment_recog=augment_recog, augment_times=augment_times)

    # Ngoài ra, bạn cũng có thể xử lý từng ảnh test và lưu ảnh annotated kết quả vào thư mục output
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    test_dir = config.TEST_DIR
    test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png'))]

    for test_image_name in test_files:
        test_image_path = os.path.join(test_dir, test_image_name)
        logger.info(f"Đang xử lý ảnh test: {test_image_name}")
        annotated_image, results = detect_and_recognize(
            test_image_path, yolo_model, recognizer,
            augment_recog=augment_recog, augment_times=augment_times
        )
        output_path = os.path.join(output_dir, f"annotated_{test_image_name}")
        cv2.imwrite(output_path, annotated_image)
        logger.info(f"Đã lưu ảnh kết quả: {output_path}")


if __name__ == "__main__":
    main()
