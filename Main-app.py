# 生成对应的显示网页
import gradio as gr
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
from datetime import datetime
import torch
# import pymysql
from datetime import datetime

# print("CUDA available:", torch.cuda.is_available())
# print("Current device:", torch.cuda.current_device())
# print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

# 加载训练后的 YOLO 模型（路径可根据需要调整）
# 加载训练后的 YOLO 模型，两个反斜杠\\ 或者一个正斜杠/
model = YOLO('E:/py_projects/safe2/runs/detect/train2/weights/best.pt').to('cuda')

#数据库的配置
# db_config = {
#     "host":"localhost",
#     "user":"root",
#     "password":"123456",
#     "database":"ai",
#     "charset":"utf8mb4" #支持中文
# }

# 数据库中添加记录的操作函数（保存至数据库）
# def save_to_database(result_text,conf):
#     try:
#         connection=pymysql.connect(**db_config)
#         cursor=connection.cursor()
#         #插入数据
#         insert_query="insert into safe(result_text,conf,timestamp) values(%s,%s,%s)"
#         timestamp=datetime.now()
#         cursor.execute(insert_query,(result_text,conf,timestamp))
#         connection.commit()
#     except Exception as e:
#         print(f"数据库操作失败{e}")
#     finally:
#         cursor.close()
#         connection.close()
#

# 中文类别映射字典
classNameObj = {
            "Hardhat": "安全帽",
            "Mask": "口罩",
            "NO-Hardhat": "未戴安全帽",
            "NO-Mask": "未戴口罩",
            "NO-Safety Vest": "未穿反光衣",
            "Person": "人",
            "Safety Cone": "安全锥",
            "Safety Vest": "反光衣",
            "machinery": "机械",
            "vehicle": "车辆"
        }

# 风险类别定义（用于高亮提醒）
risk_categories = ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]  # 你可以根据需求添加更多


#图片识别
def predict_image(image, conf_threshold, iou_threshold):

    # 使用模型进行推理
    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640)
    # 获取分类结果
    class_results = []
    risk_detected = []
    for r in results:
        # 绘制结果图像
        im_array = r.plot()
        im = Image.fromarray(im_array[..., ::-1])
        # 提取分类信息

        if r.boxes:
            for box in r.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                chinese_name = classNameObj.get(class_name, "未知")
                class_results.append(chinese_name)

                # 判断是否为风险行为
                if class_name in risk_categories:
                    risk_detected.append(chinese_name)
    # 去重并拼接结果
    unique_results = ", ".join(sorted(set(class_results), key=class_results.index)) if class_results else "未检测到目标"

    # save_to_database(unique_results,confidence)

    # 风险提示
    risk_message = "⚠️ 发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "✅ 无明显安全隐患"

    return im, f"检测结果：{unique_results}", risk_message


# 实时摄像头推理函数（用于摄像头输入）
def webcam_predict(conf_threshold, iou_threshold):
    cap = cv2.VideoCapture(0)  # 打开默认摄像头
    ret, frame = cap.read()
    if not ret:
        return "无法获取摄像头画面"

    results = model(frame, conf=conf_threshold, iou=iou_threshold, imgsz=640)
    annotated_frame = results[0].plot()

    risk_detected = []
    for r in results:
        if r.boxes:
            for box in r.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                chinese_name = classNameObj.get(class_name, "未知")

                if class_name in risk_categories:
                    risk_detected.append(chinese_name)

    # 转换为 PIL 格式以便 Gradio 显示
    im = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))

    risk_message = "⚠️ 发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "✅ 无明显安全隐患"
    result_text = ", ".join(sorted(set([classNameObj.get(model.names[int(box.cls)], "未知") for box in r.boxes]), key=[classNameObj.get(model.names[int(box.cls)], "未知") for box in r.boxes].index)) if any(r.boxes) else "未检测到目标"

    cap.release()
    return im, f"检测结果：{result_text}", risk_message


# 构建 Gradio 界面（支持上传图片和摄像头识别）
with gr.Blocks(title="建筑工地安全识别系统") as demo:
    gr.Markdown("## 🏗️ 建筑工地安全识别系统\n上传图片或打开摄像头，系统将自动识别人员穿戴情况及周边安全设备。")

    with gr.Tab("🖼️ 图片识别"):
        gr.Interface(
            fn=predict_image,
            inputs=[
                gr.Image(type="pil", label="上传建筑工地图像"),
                gr.Slider(0, 1, value=0.5, label="置信度阈值（Confidence Threshold）"),
                gr.Slider(0, 1, value=0.7, label="交并比阈值（IoU Threshold）")
            ],
            outputs=[
                gr.Image(label="识别结果图像"),
                gr.Textbox(label="检测对象（中文）"),
                gr.Textbox(label="安全风险提示", lines=2)
            ],
            title="图片识别",
            description="上传图片进行安全装备检测",
            allow_flagging="never"
        )

    with gr.Tab("📹 实时摄像头识别"):
        gr.Interface(
            fn=webcam_predict,
            inputs=[
                gr.Slider(0, 1, value=0.5, label="置信度阈值（Confidence Threshold）"),
                gr.Slider(0, 1, value=0.7, label="交并比阈值（IoU Threshold）")
            ],
            outputs=[
                gr.Image(label="识别结果图像"),
                gr.Textbox(label="检测对象（中文）"),
                gr.Textbox(label="安全风险提示", lines=2)
            ],
            title="摄像头识别",
            description="点击下方按钮开始使用摄像头",
            live=True,
            allow_flagging="never"
        )

# 启动 Gradio 应用
if __name__ == "__main__":
    #对外公开访问 这样会生成一个公网可访问的临时链接（例如：https://xxx.gradio.app），方便他人测试。
    # demo.launch(share=True)
   demo.launch()