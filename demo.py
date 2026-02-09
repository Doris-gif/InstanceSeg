import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO(r'E:\WT\AI_Train_InstanceSeg\InstanceSeg_Project\output\runs\segment\exp37\weights\best.pt')

    # 执行预测
    results = model.predict(
        source=r'E:\WT\AI_Train_InstanceSeg\InstanceSeg\M01 (18)-15.bmp',
        imgsz=640,
        device='0',  # 使用第0号GPU，如果没有GPU可以改为'cpu'
        save=True,  # 可选：保存预测结果
        show=False  # 可选：显示预测结果窗口
    )

    # 可以添加结果处理代码
    for result in results:
        print(f"预测结果: {result.boxes}")
