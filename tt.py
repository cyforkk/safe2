import gradio as gr
import pymysql
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
from datetime import datetime
from playsound import playsound
import pyttsx3

# 加载模型
model = YOLO('E:/py_projects/safe2/runs/detect/train2/weights/best.pt').to('cuda')

#数据库的配置
db_config = {
    "host":"localhost",
    "user":"root",
    "password":"123456",
    "database":"ai",
    "charset":"utf8mb4" #支持中文
}

# 数据库中添加记录的操作函数（保存至数据库）
def save_to_database(risk,result_text,conf):
    try:
        connection=pymysql.connect(**db_config)
        cursor=connection.cursor()
        #插入数据
        insert_query="insert into safe(risk,result_text,conf,timestamp) values(%s,%s,%s,%s)"
        timestamp=datetime.now()
        cursor.execute(insert_query,(risk,result_text,conf,timestamp))
        connection.commit()
    except Exception as e:
        print(f"数据库操作失败{e}")
    finally:
        cursor.close()
        connection.close()
def play_alert():
    engine = pyttsx3.init()
    engine.say("发现未戴安全设备人员，请注意")
    engine.runAndWait()
    # 绝对路径
    # playsound('E:/py_projects/safe2/alert.mp3') # 提前准备一个 alert.mp3 文件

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

# 风险类别定义
risk_categories = ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]  # 你可以根据需求添加更多

# 图像推理函数（用于上传图片）

def predict_image(image, conf_threshold, iou_threshold):
    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640
    )

    class_results = []
    risk_detected = []

    for r in results:
        im_array = r.plot()
        im = Image.fromarray(im_array[..., ::-1])

        if r.boxes:
            for box in r.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                chinese_name = classNameObj.get(class_name, "未知")
                class_results.append(chinese_name)

                if class_name in risk_categories:
                    risk_detected.append(chinese_name)

    unique_results = ", ".join(sorted(set(class_results), key=class_results.index)) if class_results else "未检测到目标"
    # 三元表达式，else后为假，join拼接字符串，set去重还是一个集合
    risk_message = "发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "无明显安全隐患"
    risk = "危险" if risk_detected else "安全"
    # 用、连接集合里面的字符串
    risk_result = "、".join(set(risk_detected)) if risk_detected else "无"
    # 调用数据库保存函数
    save_to_database(risk,risk_result, conf_threshold)
    # 添加语音提醒逻辑
    if risk_detected:
        play_alert()
    return im, f"检测结果：{unique_results}", risk_message


# 实时摄像头推理函数（用于摄像头输入）
def webcam_predict(start_button, conf_threshold, iou_threshold):
    if not start_button:  # 如果按钮未被点击，返回空值
        return None, "", ""

    cap = cv2.VideoCapture(0)  # 打开默认摄像头
    ret, frame = cap.read()
    if not ret:
        return "无法获取摄像头画面", "", ""

    results = model(frame, conf=conf_threshold, iou=iou_threshold, imgsz=640)
    annotated_frame = results[0].plot()

    class_results = []
    risk_detected = []

    for r in results:
        if r.boxes:
            for box in r.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id]
                chinese_name = classNameObj.get(class_name, "未知")
                class_results.append(chinese_name)

                if class_name in risk_categories:
                    risk_detected.append(chinese_name)

    im = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))

    risk_message = "发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "无明显安全隐患"
    result_text = ", ".join(sorted(set(class_results), key=class_results.index)) if class_results else "未检测到目标"

    risk = "危险" if risk_detected else "安全"
    # 用、连接集合里面的字符串
    risk_result = "、".join(set(risk_detected)) if risk_detected else "无"
    # 调用数据库保存函数
    save_to_database(risk, risk_result, conf_threshold)
    # 添加语音提醒逻辑
    if risk_detected:
        play_alert()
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
        with gr.Column():
            gr.Markdown("点击下方按钮开始使用摄像头")
            start_button = gr.Button("开始识别")
            conf_slider = gr.Slider(0, 1, value=0.5, label="置信度阈值（Confidence Threshold）")
            iou_slider = gr.Slider(0, 1, value=0.7, label="交并比阈值（IoU Threshold）")

        with gr.Row():
            output_image = gr.Image(label="识别结果图像")
            output_text1 = gr.Textbox(label="检测对象（中文）")
            output_text2 = gr.Textbox(label="安全风险提示", lines=2)

        start_button.click(
            fn=webcam_predict,
            inputs=[start_button, conf_slider, iou_slider],
            outputs=[output_image, output_text1, output_text2]
        )


if __name__ == "__main__":
    # demo.launch()
    #  demo.launch(share=True)共享IP,必须要网络；为false可以不用网络，因为在本地
    # 0000是你给他什么ip就是对应什么ip
    demo.launch(share=True, server_name="192.168.191.1", server_port=7860)

