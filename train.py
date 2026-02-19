from ultralytics import YOLO
from swanlab.integration.ultralytics import add_swanlab_callback
import swanlab
# YOLOv8n
def main():
    swanlab.init(project="safe2", experiment_name="safe2",)
    model = YOLO("yolov8n.pt").to("cuda")
    print(f"Model is using device: {next(model.parameters()).device}")  # 打印设备信息
    add_swanlab_callback(model)
    # 将下面的路径替换成你的绝对路径
    model.train(data="E:/py_projects/safe2/datasets/data.yaml", epochs=50, imgsz=640, batch=4, device="cuda", half=True, workers=0)
#     这段代码调用 YOLO 模型的 train 方法，使用指定参数开始模型训练。具体功能如下：
# data: 指定数据配置文件路径（data.yaml），用于定义训练集、验证集和类别信息；
# epochs=50: 设置训练总轮次为 50；
# imgsz=640: 设置输入图像尺寸为 640×640；（修改为你）
# batch=4: 设置每批次处理 4 张图像；
# device="cuda": 指定使用 GPU 进行训练；
# half=True: 启用半精度浮点数（FP16）加速训练；
# workers=0: 设置数据加载线程数为 0（通常用于 Windows 系统避免多线程问题）。
if __name__ == "__main__":
    main()