import gradio as gr
from ultralytics import YOLO
from PIL import Image
import cv2

# 加载模型
model = YOLO('E:/py_projects/safe2/runs/detect/train2/weights/best.pt').to('cuda')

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
risk_categories = ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]

# 图像推理函数（用于上传图片）
def predict_image(image, conf_threshold, iou_threshold):
    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou_threshold=iou_threshold,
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
    risk_message = "⚠️ 发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "✅ 无明显安全隐患"

    return im, f"检测结果：{unique_results}", risk_message


# 摄像头实时推理函数（持续视频流）
def webcam_stream(conf_threshold, iou_threshold):
    cap = cv2.VideoCapture(0)  # 打开默认摄像头
    if not cap.isOpened():
        yield None, "无法打开摄像头", ""
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf_threshold, iou=iou_threshold, imgsz=640)
        annotated_frame = results[0].plot()

        risk_detected = []
        labels = []

        for r in results:
            if r.boxes:
                for box in r.boxes:
                    class_id = int(box.cls)
                    class_name = model.names[class_id]
                    chinese_name = classNameObj.get(class_name, "未知")
                    labels.append(chinese_name)

                    if class_name in risk_categories:
                        risk_detected.append(chinese_name)

        # 转换为 PIL 格式以便 Gradio 显示
        im = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))

        risk_message = "⚠️ 发现以下安全隐患：" + "、".join(set(risk_detected)) if risk_detected else "✅ 无明显安全隐患"
        result_text = ", ".join(labels) if labels else "未检测到目标"

        yield im, f"检测结果：{result_text}", risk_message

        cv2.waitKey(1)

    cap.release()


# 构建 Gradio 界面
with gr.Blocks(title="建筑工地安全识别系统") as demo:
    gr.Markdown("## 🏗️ 建筑工地安全识别系统\n上传图片或打开摄像头，系统将自动识别人员穿戴情况及周边安全设备。")

    with gr.Tabs():
        with gr.TabItem("📹 实时摄像头识别"):  # 默认显示该 Tab
            gr.Markdown("页面加载即自动开始摄像头识别，请勿频繁切换参数")

            with gr.Row():
                conf_slider = gr.Slider(0, 1, value=0.5, label="置信度阈值（Confidence Threshold）")
                iou_slider = gr.Slider(0, 1, value=0.7, label="交并比阈值（IoU Threshold）")

            with gr.Row():
                output_image = gr.Image(label="识别结果图像")
                output_text1 = gr.Textbox(label="检测对象（中文）", lines=2)
                output_text2 = gr.Textbox(label="安全风险提示", lines=2)

            # 自动开始视频流识别
            demo.load(fn=webcam_stream, inputs=[conf_slider, iou_slider], outputs=[output_image, output_text1, output_text2])

        with gr.TabItem("🖼️ 图片识别"):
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


if __name__ == "__main__":
    # 如果访问不了，而且链接变为0.0.0.0:7860,是因为浏览器的问题，推荐用火狐浏览器
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)
