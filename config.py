"""应用配置文件"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 模型配置
MODEL_PATH = os.path.join(BASE_DIR, 'resNet34.pth')
NUM_CLASSES = 3
CLASS_NAMES = {'0': '合适', '1': '偏干', '2': '偏稀'}
DEVICE = 'cuda'  # 'cuda' 或 'cpu'

# 数据保存路径
SAVE_DIR = os.path.join(BASE_DIR, 'data', 'saved_frames')
DATASET_DIR = os.path.join(BASE_DIR, 'data', 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
TEST_DIR = os.path.join(DATASET_DIR, 'test')

# 服务器配置
HOST = '0.0.0.0'
PORT = 5000
DEBUG = True

# 相机默认配置
DEFAULT_CAMERA_INDEX = 0
DEFAULT_RTSP_USER = 'admin'
DEFAULT_RTSP_PASS = ''
DEFAULT_RTSP_IP = '192.168.1.64'
RTSP_PORT = 554
RTSP_PATH = '/h264/ch1/main/av_stream'
