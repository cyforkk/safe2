# 建筑工地安全识别系统

基于 YOLOv8 的建筑工地安全监控系统，可检测人员安全装备佩戴情况（安全帽、口罩、反光衣等），支持图片检测和实时摄像头监控。包含移动端 App（DCloud/MUI），通过 iframe 嵌入 Gradio 检测界面，提供登录注册功能。

## 系统架构

```
┌─────────────────┐     HTTP      ┌──────────────────┐     CUDA      ┌───────────┐
│   移动端 App     │ ──────────→  │  Gradio 后端      │ ──────────→  │  YOLOv8   │
│  (safe_ui)      │   iframe      │  (Python)        │   推理        │  模型      │
│  登录/注册/主页  │              │  :7860           │              │  best.pt  │
└─────────────────┘              └──────┬───────────┘              └───────────┘
                                        │
                                        │ pymysql
                                        ▼
                                 ┌──────────────┐
                                 │    MySQL      │
                                 │  检测记录存储  │
                                 └──────────────┘
```

## 检测类别

| 类别 | 中文 | 是否为风险项 |
|------|------|:---:|
| Hardhat | 安全帽 | |
| Mask | 口罩 | |
| NO-Hardhat | 未戴安全帽 | 是 |
| NO-Mask | 未戴口罩 | 是 |
| NO-Safety Vest | 未穿反光衣 | 是 |
| Person | 人 | |
| Safety Cone | 安全锥 | |
| Safety Vest | 反光衣 | |
| machinery | 机械 | |
| vehicle | 车辆 | |

## 项目结构

```
safe2/
├── Main-app.py                # 基础版后端（Gradio，图片+摄像头检测，无数据库）
├── real_ time_monitoring.py   # 实时监控版后端（自动开启摄像头视频流）
├── tt.py                      # 完整版后端（含 MySQL 记录 + 语音报警）
├── train.py                   # 模型训练脚本（YOLOv8 + SwanLab）
├── alert.mp3                  # 报警音效文件
├── safe_ui/                   # 移动端前端（DCloud/MUI 框架）
│   ├── login.html             # 登录页面
│   ├── register.html          # 注册页面
│   ├── main.html              # 主页面（iframe 嵌入 Gradio 检测界面）
│   ├── manifest.json          # DCloud 应用配置（支持 Android/iOS）
│   ├── css/
│   │   ├── mui.css
│   │   └── mui.min.css
│   ├── js/
│   │   ├── mui.js
│   │   └── mui.min.js
│   └── fonts/
│       └── mui.ttf
├── datasets/
│   ├── data.yaml              # 数据集配置（10个类别、路径）
│   ├── images/                # 训练/验证/测试图片
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/                # YOLO 格式标注文件
│       ├── train/
│       ├── val/
│       └── test/
├── runs/
│   └── detect/train2/weights/
│       └── best.pt            # 训练好的最佳模型权重
└── README.md
```

## 技术栈

### 后端（AI 检测服务）
- **模型**: YOLOv8（ultralytics）
- **Web 界面**: Gradio
- **图像处理**: OpenCV, Pillow
- **GPU 加速**: PyTorch CUDA
- **数据库**: MySQL（pymysql，tt.py 中使用）
- **语音报警**: pyttsx3（tt.py 中使用）
- **训练监控**: SwanLab

### 前端（移动端 App）
- **框架**: DCloud（HBuilder）
- **UI 库**: MUI
- **图标**: Font Awesome
- **平台**: Android / iOS
- **入口**: login.html

## 环境要求

### 后端
- Python 3.8+
- NVIDIA GPU（支持 CUDA）
- 依赖库：

```bash
pip install ultralytics gradio opencv-python pillow torch pymysql pyttsx3 swanlab
```

### 前端
- HBuilderX（DCloud 官方 IDE）
- 或任意浏览器直接打开 `login.html` 调试

## 后端运行模式

### 1. Main-app.py — 基础版（推荐快速体验）

提供图片上传检测和摄像头单帧检测，无需数据库。

```bash
python Main-app.py
```

访问 `http://127.0.0.1:7860`

### 2. real_ time_monitoring.py — 实时监控版

页面加载后自动开启摄像头，持续进行视频流检测。支持公网分享。

```bash
python "real_ time_monitoring.py"
```

访问 `http://0.0.0.0:7860`（支持 `share=True` 生成公网链接）

### 3. tt.py — 完整版（数据库 + 语音报警）

在基础版之上增加：
- 检测结果自动写入 MySQL 数据库
- 发现未佩戴安全装备时语音播报提醒

需提前配置 MySQL：

```sql
CREATE DATABASE ai CHARACTER SET utf8mb4;

CREATE TABLE safe (
    id INT AUTO_INCREMENT PRIMARY KEY,
    risk VARCHAR(50),
    result_text TEXT,
    conf FLOAT,
    timestamp DATETIME
);
```

数据库连接配置在 `tt.py` 中修改：

```python
db_config = {
    "host": "localhost",
    "user": "root",
    "password": "你的密码",
    "database": "ai",
    "charset": "utf8mb4"
}
```

```bash
python tt.py
```

## 前端移动端 App

### 页面说明

| 页面 | 功能 |
|------|------|
| `login.html` | 用户登录（用户名仅限字母数字，密码6-16位，含密码显示/隐藏） |
| `register.html` | 用户注册（含确认密码校验） |
| `main.html` | 主页面，通过 iframe 嵌入 Gradio 检测界面（`http://192.168.191.1:7860`） |

### 前端接口

登录和注册通过 fetch 请求后端 Servlet：

| 接口 | 地址 | 方法 | 参数 |
|------|------|------|------|
| 登录 | `/safe_Server/Admin_Servlet` | POST | `admName`, `admPwd` |
| 注册 | `/safe_Server/Register_Servlet` | POST | `admName`, `admPwd` |

### 网络配置

前端中硬编码了后端地址 `192.168.191.1`，部署时需根据实际网络环境修改：

- `login.html` 第120行：登录接口地址
- `register.html` 第109行：注册接口地址
- `main.html` 第21行：Gradio iframe 嵌入地址

### 运行方式

**方式一：HBuilderX 运行（推荐）**
1. 用 HBuilderX 打开 `safe_ui/` 目录
2. 连接手机或模拟器
3. 运行到 Android/iOS 设备

**方式二：浏览器调试**
1. 直接用浏览器打开 `safe_ui/login.html`
2. 确保后端 Gradio 服务和 Servlet 服务已启动

## 模型训练

如需重新训练模型：

1. 准备数据集到 `datasets/` 目录，确保 `data.yaml` 路径正确
2. 下载预训练权重（训练时会自动下载 `yolov8n.pt`）
3. 运行训练：

```bash
python train.py
```

训练参数（在 `train.py` 中配置）：
- `epochs`: 50
- `imgsz`: 640
- `batch`: 4
- `device`: cuda
- `half`: True（FP16 加速）

训练完成后模型保存在 `runs/detect/` 目录下。

## 部署清单

完整部署需要启动以下服务：

1. **MySQL** — 数据库服务（存储用户信息和检测记录）
2. **Servlet 后端**（如 Tomcat）— 处理登录/注册请求（需另行部署 safe_Server）
3. **Gradio 后端** — AI 检测服务（`python tt.py`，端口 7860）
4. **移动端 App** — 通过 HBuilderX 打包安装到手机

确保三个服务在同一局域网内，移动端可访问后端地址。
