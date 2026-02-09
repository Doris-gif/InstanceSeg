import os
import json
import time
import yaml
import glob
from datetime import datetime
from ultralytics import YOLO
import cv2
import numpy as np


def load_config(config_path):
    """加载YAML格式的配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def get_latest_model_dir(project_dir):
    """获取项目目录下最新创建的模型子目录"""
    if not os.path.exists(project_dir):
        raise ValueError(f"项目目录 {project_dir} 不存在")

    subdirs = [d for d in glob.glob(os.path.join(project_dir, '*')) if os.path.isdir(d)]
    if not subdirs:
        raise ValueError(f"项目目录 {project_dir} 下无模型子目录")

    subdirs.sort(key=lambda x: os.path.getctime(x), reverse=True)
    return subdirs[0]


def ensure_contour_closed(contour_points):
    """确保轮廓首尾相连（闭合）"""
    if not contour_points:
        return []
    first = contour_points[0]
    last = contour_points[-1]
    if abs(first[0] - last[0]) > 1 or abs(first[1] - last[1]) > 1:
        contour_points.append(first.copy())
    return contour_points


def get_complete_boundary_points(mask_8bit):
    """提取完整、有序的掩码边界点"""
    kernel = np.ones((3, 3), np.uint8)
    mask_closed = cv2.morphologyEx(mask_8bit, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask_clean = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask_clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return []

    largest_contour = max(contours, key=cv2.contourArea)
    contour_points = [point[0].tolist() for point in largest_contour]
    return ensure_contour_closed(contour_points)


def process_single_image(model, img_path, result_dir, class_names, imgsz):
    """处理单张图片"""
    start_time = time.time()

    # 读取原始图像
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"警告：无法读取图片 {img_path}，已跳过...")
        return False
    if img.ndim == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    orig_h, orig_w = img.shape[:2]  # 原始图像高、宽

    # 执行推理并获取结果
    results = model(img, conf=0.5, imgsz=imgsz)
    inference_time = time.time() - start_time

    img_results = {
        "image_path": img_path,
        "image_name": os.path.basename(img_path),
        "inference_time_seconds": inference_time,
        "timestamp": datetime.now().isoformat(),
        "detections": []
    }

    for result in results:
        masks = result.masks
        boxes = result.boxes

        
        model_h, model_w = result.masks.shape[1:] if masks is not None else (imgsz, imgsz)
        
        scale = min(model_w / orig_w, model_h / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        
        dx = (model_w - new_w) // 2  # 水平偏移（左填充）
        dy = (model_h - new_h) // 2  # 垂直偏移（上填充）
        
        print(f"原始尺寸: ({orig_w}, {orig_h}), 模型输入: ({model_w}, {model_h})")
        print(f"缩放比例: {scale:.4f}, 填充偏移: (dx={dx}, dy={dy})")

        if boxes is not None:
            for i, box in enumerate(boxes):
                class_id = int(box.cls)
                class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                confidence = float(box.conf)

                bbox = [round(x) for x in box.xyxy[0].tolist()]
                print(f"边界框坐标: {bbox} (应包含所有掩码点)")

                mask_data = None
                if masks is not None and i < len(masks.data):
                    # 获取掩码并提取边界点（模型输入尺寸下的坐标）
                    mask = masks.data[i].cpu().numpy()
                    mask_8bit = (mask.squeeze() * 255).astype(np.uint8)
                    boundary_points = get_complete_boundary_points(mask_8bit)

                    if boundary_points:
                        
                        original_points = []
                        for (x, y) in boundary_points:
                           
                            x_unpadded = x - dx
                            y_unpadded = y - dy
                            
                            
                            if 0 <= x_unpadded < new_w and 0 <= y_unpadded < new_h:
                                # 3. 除以缩放比例（还原到原始图像尺寸）
                                x_orig = x_unpadded / scale
                                y_orig = y_unpadded / scale
                                # 4. 四舍五入并限制范围
                                x_orig_clamped = max(0, min(orig_w - 1, round(x_orig)))
                                y_orig_clamped = max(0, min(orig_h - 1, round(y_orig)))
                                original_points.append([x_orig_clamped, y_orig_clamped])

                        # 确保轮廓闭合
                        if original_points:
                            original_points = ensure_contour_closed(original_points)
                            mask_data = [original_points]

                # 构建检测结果
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": bbox,
                    "mask": mask_data
                }
                img_results["detections"].append(detection)

    # 保存结果
    img_basename = os.path.basename(img_path)
    img_name_without_ext = os.path.splitext(img_basename)[0]
    result_filename = f"{img_name_without_ext}.json"
    result_path = os.path.join(result_dir, result_filename)

    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(img_results, f, indent=4, ensure_ascii=False)

    print(f"已处理 {img_basename}，耗时 {inference_time:.4f} 秒\n")
    return True


def process_images(model, image_dir, result_dir, dataset_type, class_names, imgsz):
    """批量处理图片"""
    if not os.path.exists(image_dir):
        print(f"警告：图片目录 {image_dir} 不存在，已跳过...")
        return

    dataset_result_dir = os.path.join(result_dir, dataset_type)
    os.makedirs(dataset_result_dir, exist_ok=True)

    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.JPG', '*.PNG', '*.JPEG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))

    if not image_paths:
        print(f"图片目录 {image_dir} 下无图片")
        return

    print(f"正在处理 {dataset_type} 集的 {len(image_paths)} 张图片...")
    success_count = 0
    for img_path in image_paths:
        if process_single_image(model, img_path, dataset_result_dir, class_names, imgsz):
            success_count += 1

    print(f"{dataset_type} 集处理完成：{success_count}/{len(image_paths)} 张图片处理成功")


def main():
    """主函数"""
    config_path = "config_segment.yaml"
    config = load_config(config_path)

    # 从配置文件获取推理尺寸
    imgsz = config.get('training', {}).get('imgsz', 640)
    print(f"从配置文件获取推理尺寸：{imgsz}")

    project_dir = config.get('output', {}).get('project')
    if not project_dir:
        raise ValueError("配置文件中未指定项目目录（output.project）")

    latest_model_dir = get_latest_model_dir(project_dir)
    print(f"使用最新的模型目录：{latest_model_dir}")

    model_path = os.path.join(latest_model_dir, 'weights', 'best.pt')
    if not os.path.exists(model_path):
        raise ValueError(f"模型文件 {model_path} 不存在")

    print(f"从 {model_path} 加载模型...")
    model = YOLO(model_path)

    class_names = config.get('dataset', {}).get('names', [])

    inference_result_dir = os.path.join(latest_model_dir, 'inference_results')
    os.makedirs(inference_result_dir, exist_ok=True)

    # 处理数据集
    if config.get('train_inference', 0) == 1:
        train_image_dir = config.get('dataset', {}).get('train_images')
        if train_image_dir:
            process_images(model, train_image_dir, inference_result_dir, 'train', class_names, imgsz)

    if config.get('val_inference', 0) == 1:
        val_image_dir = config.get('dataset', {}).get('val_images')
        if val_image_dir:
            process_images(model, val_image_dir, inference_result_dir, 'val', class_names, imgsz)

    if config.get('test_inference', 0) == 1:
        test_image_dir = config.get('dataset', {}).get('test_images')
        if test_image_dir:
            process_images(model, test_image_dir, inference_result_dir, 'test', class_names, imgsz)

    print("推理已成功完成")


if __name__ == "__main__":
    main()
    