"""训练相关API"""

import threading
from flask import Blueprint, request, jsonify
from app.ml.trainer import organize_images, TORCH_AVAILABLE as ML_AVAILABLE
if ML_AVAILABLE:
    from app.ml.trainer import create_dataloaders, train_model
    from app.ml.classifier import ModelManager
from config import SAVE_DIR

train_bp = Blueprint('train', __name__)

# 训练任务状态
_train_tasks = {}
_train_lock = threading.Lock()


@train_bp.route('/organize', methods=['POST'])
def organize():
    """组织采集数据到训练/测试集"""
    source_dir = SAVE_DIR
    try:
        train_path, test_path, stats = organize_images(source_dir)
        return jsonify({
            'success': True,
            'train_path': train_path,
            'test_path': test_path,
            'stats': stats
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'数据组织失败: {str(e)}'})


@train_bp.route('/start', methods=['POST'])
def start_training():
    """启动模型训练（后台线程）"""
    data = request.get_json(silent=True) or {}
    epochs = data.get('epochs', 10)
    lr = data.get('lr', 0.001)

    if not ML_AVAILABLE:
        return jsonify({'success': False, 'message': 'PyTorch未安装，无法训练'})

    task_id = str(threading.current_thread().ident) + '-' + str(id(data))

    with _train_lock:
        # 检查是否已有训练在进行
        for tid, task in _train_tasks.items():
            if task.get('status') == 'running':
                return jsonify({'success': False, 'message': '已有训练任务在运行'})

        _train_tasks[task_id] = {
            'status': 'running',
            'progress': 0,
            'epochs': epochs,
            'history': [],
            'message': '正在准备训练数据...'
        }

    def _run_training():
        try:
            # 1. 组织数据
            train_path, test_path, stats = organize_images(SAVE_DIR)
            with _train_lock:
                _train_tasks[task_id]['message'] = f'数据组织完成: 训练{stats["train_count"]}张, 测试{stats["test_count"]}张'

            # 2. 创建数据加载器
            train_loader, test_loader, train_len, test_len = create_dataloaders(train_path, test_path)

            # 3. 训练
            def on_epoch(epoch, loss, acc):
                with _train_lock:
                    _train_tasks[task_id]['progress'] = int(epoch / epochs * 100)
                    _train_tasks[task_id]['history'].append({
                        'epoch': epoch, 'loss': round(loss, 4), 'acc': round(acc, 4)
                    })
                    _train_tasks[task_id]['message'] = f'Epoch {epoch}/{epochs} - Loss: {loss:.4f}, Acc: {acc:.4f}'

            result = train_model(train_loader, epochs=epochs, lr=lr, callback=on_epoch)

            # 4. 重新加载模型
            ModelManager().reload_model()

            with _train_lock:
                _train_tasks[task_id]['status'] = 'completed'
                _train_tasks[task_id]['progress'] = 100
                _train_tasks[task_id]['result'] = result
                _train_tasks[task_id]['message'] = f'训练完成! 最终Loss: {result["final_loss"]:.4f}, Acc: {result["final_acc"]:.4f}'

        except Exception as e:
            with _train_lock:
                _train_tasks[task_id]['status'] = 'error'
                _train_tasks[task_id]['message'] = f'训练失败: {str(e)}'

    t = threading.Thread(target=_run_training, daemon=True)
    t.start()

    return jsonify({'success': True, 'task_id': task_id, 'message': '训练已启动'})


@train_bp.route('/status', methods=['GET'])
def training_status():
    """获取训练状态"""
    with _train_lock:
        # 返回最新的训练任务
        if not _train_tasks:
            return jsonify({'status': 'idle', 'message': '无训练任务'})

        latest_task_id = list(_train_tasks.keys())[-1]
        return jsonify(_train_tasks[latest_task_id])
