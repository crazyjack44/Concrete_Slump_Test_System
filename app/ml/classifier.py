"""AI预测模块 - 模型单例加载，避免重复加载权重

支持无torch环境的优雅降级
"""

import threading

try:
    import torch
    import torchvision.transforms as transforms
    from app.ml.resnet34 import resnet34
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import MODEL_PATH, NUM_CLASSES, CLASS_NAMES, DEVICE


class ModelManager:
    """模型单例管理器，线程安全"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._model = None
                cls._instance._device = None
        return cls._instance

    @property
    def available(self):
        return TORCH_AVAILABLE

    def load_model(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch未安装，无法加载模型")
        if self._model is not None:
            return self._model

        self._device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
        self._model = resnet34(num_classes=NUM_CLASSES).to(self._device)
        state_dict = torch.load(MODEL_PATH, map_location=self._device)
        self._model.load_state_dict(state_dict)
        self._model.eval()
        return self._model

    @property
    def model(self):
        if self._model is None:
            self.load_model()
        return self._model

    @property
    def device(self):
        if self._device is None:
            self.load_model()
        return self._device

    def reload_model(self):
        self._model = None
        self._device = None
        return self.load_model()


# 预测用的数据变换
if TORCH_AVAILABLE:
    _predict_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])


def predict(img):
    """
    对输入图像进行坍落度分类预测

    Args:
        img: numpy数组, float32类型, shape (H, W, 3)

    Returns:
        dict: {
            'class_name': str,
            'class_id': int,
            'confidence': float,
            'inference_time_ms': float
        }
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch未安装，无法执行预测")

    manager = ModelManager()

    img_tensor = _predict_transform(img)
    img_tensor = torch.unsqueeze(img_tensor, dim=0).to(manager.device)

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        starter.record()
        output = manager.model(img_tensor)
        ender.record()
        torch.cuda.synchronize()
        inference_time = starter.elapsed_time(ender)

        output = torch.squeeze(output)
        probabilities = torch.softmax(output, dim=0)
        class_id = torch.argmax(probabilities).cpu().item()
        confidence = probabilities[class_id].cpu().item()

    return {
        'class_name': CLASS_NAMES[str(class_id)],
        'class_id': class_id,
        'confidence': round(confidence, 4),
        'inference_time_ms': round(inference_time, 2)
    }
