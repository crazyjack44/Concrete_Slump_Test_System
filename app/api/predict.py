"""预测相关API"""

import os
import cv2
import time
import threading
import uuid
from flask import Blueprint, request, jsonify
from app.api.camera import get_latest_frame
from app.ml.classifier import predict as ml_predict, ModelManager, TORCH_AVAILABLE as ML_AVAILABLE
from config import SAVE_DIR, CLASS_NAMES

predict_bp = Blueprint('predict', __name__)

# 任务状态存储
_task_store = {}
_task_lock = threading.Lock()

# 采集计数器
_capture_count = 0


@predict_bp.route('/analyze', methods=['POST'])
def analyze():
    """对当前截取帧进行AI预测"""
    frame = get_latest_frame()
    if frame is None:
        return jsonify({'success': False, 'message': '请先截取视频帧'})

    if not ML_AVAILABLE:
        return jsonify({'success': False, 'message': 'PyTorch未安装，无法执行预测'})

    try:
        frame_float = frame.astype('float32')
        result = ml_predict(frame_float)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'message': f'预测失败: {str(e)}'})


@predict_bp.route('/analyze_upload', methods=['POST'])
def analyze_upload():
    """对上传的图片进行预测"""
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': '请上传图片'})

    file = request.files['image']
    import numpy as np
    from PIL import Image
    import io

    try:
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        img_array = np.array(img, dtype=np.float32)
        result = predict(img_array)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'message': f'预测失败: {str(e)}'})


@predict_bp.route('/save', methods=['POST'])
def save_result():
    """保存采集结果（图像+元数据）"""
    global _capture_count

    data = request.get_json(silent=True) or {}
    frame = get_latest_frame()
    if frame is None:
        return jsonify({'success': False, 'message': '请先截取视频帧'})

    concrete_type = data.get('concrete_type', '0')  # C30=0, C20=1, C35=2
    slump_value = data.get('slump', '')
    human_label = data.get('human_label', '0')  # 合适=0, 偏干=1, 偏稀=2
    pred_label = data.get('pred_label', '')
    timestamp = data.get('timestamp', time.strftime('%Y%m%d%H%M%S'))

    if not slump_value:
        return jsonify({'success': False, 'message': '请输入坍落度值'})

    _capture_count += 1
    filename = f"{_capture_count}_{concrete_type}_{slump_value}_{human_label}_{pred_label}_{timestamp}.png"
    filepath = os.path.join(SAVE_DIR, filename)

    os.makedirs(SAVE_DIR, exist_ok=True)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, frame_bgr)

    return jsonify({
        'success': True,
        'message': '保存成功',
        'filepath': filepath,
        'filename': filename,
        'capture_count': _capture_count
    })


@predict_bp.route('/count', methods=['GET'])
def get_count():
    """获取采集次数"""
    return jsonify({'count': _capture_count})
