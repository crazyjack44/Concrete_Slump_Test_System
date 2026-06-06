"""摄像头相关API"""

import cv2
import base64
import numpy as np
import threading
import time
from flask import Blueprint, request, jsonify
from config import DEFAULT_RTSP_IP, DEFAULT_RTSP_USER, DEFAULT_RTSP_PASS, RTSP_PORT, RTSP_PATH

camera_bp = Blueprint('camera', __name__)

# 全局相机状态
_camera_state = {
    'is_open': False,
    'camera_type': 'local',  # 'local' 或 'rtsp'
    'camera_index': 0,
    'rtsp_url': '',
    'rtsp_user': DEFAULT_RTSP_USER,
    'rtsp_pass': DEFAULT_RTSP_PASS,
    'rtsp_ip': DEFAULT_RTSP_IP,
}
_capture = None
_capture_lock = threading.Lock()
_latest_frame = None
_latest_frame_lock = threading.Lock()


def _build_rtsp_url(user, password, ip):
    return f"rtsp://{user}:{password}@{ip}:{RTSP_PORT}{RTSP_PATH}"


@camera_bp.route('/open', methods=['POST'])
def open_camera():
    """打开摄像头"""
    global _capture, _latest_frame

    data = request.get_json(silent=True) or {}
    camera_type = data.get('type', 'local')
    camera_index = data.get('index', 0)

    with _capture_lock:
        if _camera_state['is_open'] and _capture is not None:
            _capture.release()

        if camera_type == 'local':
            _capture = cv2.VideoCapture(camera_index)
            _camera_state['camera_type'] = 'local'
            _camera_state['camera_index'] = camera_index
        else:
            rtsp_url = _build_rtsp_url(
                _camera_state['rtsp_user'],
                _camera_state['rtsp_pass'],
                _camera_state['rtsp_ip']
            )
            _capture = cv2.VideoCapture(rtsp_url)
            _camera_state['camera_type'] = 'rtsp'
            _camera_state['rtsp_url'] = rtsp_url

        if not _capture.isOpened():
            return jsonify({'success': False, 'message': '摄像头连接失败'})

        _camera_state['is_open'] = True
        return jsonify({'success': True, 'message': '摄像头已打开'})


@camera_bp.route('/close', methods=['POST'])
def close_camera():
    """关闭摄像头"""
    global _capture, _latest_frame

    with _capture_lock:
        if _capture is not None:
            _capture.release()
            _capture = None
        _camera_state['is_open'] = False
        _latest_frame = None
        return jsonify({'success': True, 'message': '摄像头已关闭'})


@camera_bp.route('/status', methods=['GET'])
def camera_status():
    """获取摄像头状态"""
    return jsonify({
        'is_open': _camera_state['is_open'],
        'camera_type': _camera_state['camera_type'],
        'rtsp_ip': _camera_state['rtsp_ip'],
    })


@camera_bp.route('/config', methods=['POST'])
def config_rtsp():
    """配置RTSP连接参数"""
    data = request.get_json(silent=True) or {}
    _camera_state['rtsp_user'] = data.get('user', DEFAULT_RTSP_USER)
    _camera_state['rtsp_pass'] = data.get('password', DEFAULT_RTSP_PASS)
    _camera_state['rtsp_ip'] = data.get('ip', DEFAULT_RTSP_IP)
    return jsonify({'success': True, 'message': 'RTSP配置已更新'})


@camera_bp.route('/frame', methods=['GET'])
def get_frame():
    """获取当前帧（base64编码JPEG）"""
    global _latest_frame

    with _capture_lock:
        if _capture is None or not _capture.isOpened():
            return jsonify({'success': False, 'message': '摄像头未打开'})

        ret, img = _capture.read()
        if not ret:
            return jsonify({'success': False, 'message': '无法读取帧'})

    # 翻转（原代码中有垂直翻转）
    frame = cv2.flip(img, 0)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 保存最新帧供预测使用
    with _latest_frame_lock:
        _latest_frame = frame_rgb.copy()

    # 编码为base64
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'success': True,
        'frame': f'data:image/jpeg;base64,{jpg_as_text}',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    })


@camera_bp.route('/capture', methods=['POST'])
def capture_frame():
    """截取当前帧并保存用于预测"""
    global _latest_frame

    with _capture_lock:
        if _capture is None or not _capture.isOpened():
            return jsonify({'success': False, 'message': '摄像头未打开'})

        ret, img = _capture.read()
        if not ret:
            return jsonify({'success': False, 'message': '无法读取帧'})

    frame = cv2.flip(img, 0)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with _latest_frame_lock:
        _latest_frame = frame_rgb.copy()

    # 编码为base64用于前端显示
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')

    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    filename_ts = time.strftime('%Y%m%d%H%M%S')

    return jsonify({
        'success': True,
        'frame': f'data:image/jpeg;base64,{jpg_as_text}',
        'timestamp': timestamp,
        'filename_ts': filename_ts
    })


def get_latest_frame():
    """获取最新帧（供预测模块调用）"""
    with _latest_frame_lock:
        return _latest_frame.copy() if _latest_frame is not None else None
