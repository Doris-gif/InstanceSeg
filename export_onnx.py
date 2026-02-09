import os
import shutil
import yaml
from ultralytics import YOLO


def find_latest_run_folder_by_time(base_dir):
    """按文件夹创建时间排序，返回最新的训练结果文件夹"""
    if not os.path.exists(base_dir):
        raise ValueError(f"训练输出目录不存在: {base_dir}")

    # 获取所有子文件夹的路径
    subfolders = [
        os.path.join(base_dir, f)
        for f in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, f))
    ]

    if not subfolders:
        raise ValueError(f"在 {base_dir} 中未找到任何训练结果文件夹")

    # 按文件夹的创建时间排序（最新的在前面）
    subfolders.sort(key=lambda x: os.path.getctime(x), reverse=True)

    # 返回最新的文件夹
    return subfolders[0]


def main():
    # 加载配置文件
    config_path = "config_segment.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 解析配置参数
    output_project = config['output']['project']
    imgsz = config['training']['imgsz']
    onnx_save_path = config['onnx_save_path']
    onnx_name = config['onnx_name']

    # 确保输出目录存在
    os.makedirs(onnx_save_path, exist_ok=True)

    # 新增：删除目标目录中所有已存在的ONNX文件
    try:
        # 遍历目标目录中的所有文件
        for filename in os.listdir(onnx_save_path):
            # 检查是否为ONNX文件
            if filename.lower().endswith('.onnx'):
                file_path = os.path.join(onnx_save_path, filename)
                # 删除文件
                os.remove(file_path)
                print(f"已删除旧的ONNX文件: {file_path}")
    except Exception as e:
        print(f"清理旧ONNX文件时出错: {str(e)}")
        return

    # 查找最新的训练文件夹（按创建时间）
    try:
        latest_run_dir = find_latest_run_folder_by_time(output_project)
        print(f"找到最新的训练文件夹（按创建时间）: {latest_run_dir}")
    except Exception as e:
        print(f"查找训练文件夹失败: {str(e)}")
        return

    # 构建best.pt模型路径和默认ONNX保存路径
    best_pt_path = os.path.join(latest_run_dir, "weights", "best.pt")
    default_onnx_path = os.path.join(latest_run_dir, "weights", "best.onnx")  # YOLO默认导出路径

    if not os.path.exists(best_pt_path):
        print(f"错误：在 {best_pt_path} 未找到best.pt模型文件")
        return

    # 构建目标ONNX输出路径
    target_onnx_path = os.path.join(onnx_save_path, f"{onnx_name}.onnx")

    # 加载模型并导出为ONNX
    try:
        print(f"加载模型: {best_pt_path}")
        model = YOLO(best_pt_path)

        print(f"开始导出ONNX模型，输入尺寸: {imgsz}x{imgsz}")
        # 导出ONNX（先保存到默认路径）
        exported_path = model.export(
            format="onnx",
            imgsz=imgsz,
            batch=1,
            dynamic=False,
            simplify=True,
            opset=12
        )

        # 检查默认路径是否存在导出的模型
        if not exported_path or not os.path.exists(exported_path):
            print(f"导出失败，未在默认路径找到模型: {exported_path}")
            return

        # 移动文件到目标路径
        shutil.move(exported_path, target_onnx_path)
        print(f"ONNX模型已成功: {target_onnx_path}")
        print(f"文件大小: {os.path.getsize(target_onnx_path) / (1024 * 1024):.2f} MB")

    except Exception as e:
        print(f"导出过程出错: {str(e)}")


if __name__ == "__main__":
    main()
