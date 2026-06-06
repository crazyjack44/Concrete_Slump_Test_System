# Concrete Slump Prediction System / 混凝土坍落度预测系统

基于 ResNet34 的混凝土坍落度智能分类系统，通过摄像头采集混凝土图像，利用深度学习模型实时预测坍落度状态。

## 功能特性

- **实时视频采集** - 支持本地USB摄像头和海康威视RTSP相机
- **AI智能预测** - 基于 ResNet34 的3分类模型（合适/偏干/偏稀）
- **数据采集管理** - 自动保存图像与标注信息，支持人工标注
- **模型微调训练** - 在线微调训练，自动组织训练/测试数据集
- **Web界面** - 现代化Web界面，前后端分离架构

## 系统架构

```
├── run.py                  # 启动入口
├── config.py               # 配置文件
├── resNet34.pth            # 模型权重（需自行放置）
├── app/
│   ├── __init__.py         # Flask应用工厂
│   ├── api/                # API接口层
│   │   ├── main.py         # 页面路由
│   │   ├── camera.py       # 摄像头API
│   │   ├── predict.py      # 预测API
│   │   └── train.py        # 训练API
│   ├── ml/                 # 机器学习模块
│   │   ├── resnet34.py     # 模型定义
│   │   ├── classifier.py   # 推理模块（单例加载）
│   │   └── trainer.py      # 训练模块
│   ├── templates/
│   │   └── index.html      # Web前端界面
│   └── static/             # 静态资源
└── data/
    ├── saved_frames/       # 采集的图像
    └── dataset/            # 训练数据集
        ├── train/
        └── test/
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 放置模型权重

将训练好的 `resNet34.pth` 模型文件放到项目根目录。

### 3. 启动服务

```bash
python run.py
```

访问 http://localhost:5000 即可使用。

### 4. 使用流程

1. 选择相机类型（本地/海康），点击"打开摄像头"
2. 点击"截取视频帧"捕获当前画面
3. 点击"开始预测"进行AI分析
4. 填写混凝土标号、坍落度值、人工标注
5. 点击"保存结果"存储数据
6. 积累足够数据后，点击"训练模式"微调模型

## API接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/camera/open` | POST | 打开摄像头 |
| `/api/camera/close` | POST | 关闭摄像头 |
| `/api/camera/frame` | GET | 获取当前帧 |
| `/api/camera/capture` | POST | 截取帧 |
| `/api/camera/config` | POST | 配置RTSP参数 |
| `/api/predict/analyze` | POST | AI预测 |
| `/api/predict/analyze_upload` | POST | 上传图片预测 |
| `/api/predict/save` | POST | 保存结果 |
| `/api/train/start` | POST | 启动训练 |
| `/api/train/status` | GET | 训练状态 |

## 配置说明

编辑 `config.py` 修改系统配置：

- `DEVICE` - 推理设备（cuda/cpu）
- `MODEL_PATH` - 模型权重路径
- `HOST` / `PORT` - 服务器地址和端口
- `SAVE_DIR` - 图像保存目录

## 分类类别

| 类别ID | 名称 | 说明 |
|--------|------|------|
| 0 | 合适 | 坍落度符合标准 |
| 1 | 偏干 | 混凝土偏干，坍落度不足 |
| 2 | 偏稀 | 混凝土偏稀，坍落度过大 |

## 技术栈

- **后端**: Flask + PyTorch + OpenCV
- **前端**: 原生 HTML/CSS/JS
- **模型**: ResNet34 (3-class)
- **推理**: CUDA GPU加速

## License

MIT
