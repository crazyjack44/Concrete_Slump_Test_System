"""数据集管理与模型训练模块

支持无torch环境的优雅降级
"""

import os
import shutil
import pathlib

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    from PIL import Image
    from app.ml.resnet34 import resnet34
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import MODEL_PATH, NUM_CLASSES, TRAIN_DIR, TEST_DIR, DEVICE


def organize_images(source_directory):
    """将采集的图像按文件名中的标注分类到训练/测试目录"""
    train_path = TRAIN_DIR
    test_path = TEST_DIR

    for path in [train_path, test_path]:
        os.makedirs(path, exist_ok=True)

    train_count = 0
    test_count = 0
    total = 0

    for filename in sorted(os.listdir(source_directory)):
        if not filename.endswith('.png'):
            continue

        total += 1
        parts = filename.split('_')
        if len(parts) < 4:
            continue

        human_label = parts[3]

        if total % 5 != 0:
            train_count += 1
            new_name = f"{train_count}.png"
            dest_dir = os.path.join(train_path, human_label)
        else:
            test_count += 1
            new_name = f"{test_count}.png"
            dest_dir = os.path.join(test_path, human_label)

        os.makedirs(dest_dir, exist_ok=True)
        src = os.path.join(source_directory, filename)
        dst = os.path.join(dest_dir, new_name)
        shutil.copy2(src, dst)

    stats = {'total': total, 'train_count': train_count, 'test_count': test_count}
    return train_path, test_path, stats


def find_classes(directory):
    """扫描目录获取类别名称和索引映射"""
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())
    if not classes:
        raise FileNotFoundError(f"在 {directory} 中未找到类别目录")
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    return classes, class_to_idx


if TORCH_AVAILABLE:

    class SlumpDataset(Dataset):
        """混凝土坍落度图像数据集"""

        def __init__(self, target_dir, transform=None):
            self.paths = list(pathlib.Path(target_dir).glob("*/*.png"))
            self.transform = transform
            self.classes, self.class_to_idx = find_classes(target_dir)

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            img = Image.open(self.paths[index])
            class_name = self.paths[index].parent.name
            class_idx = self.class_to_idx[class_name]
            if self.transform:
                img = self.transform(img)
            return img, class_idx

    def create_dataloaders(train_path, test_path, train_batch=8, test_batch=8):
        """创建训练和测试数据加载器"""
        train_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        test_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

        train_data = SlumpDataset(target_dir=train_path, transform=train_transforms)
        test_data = SlumpDataset(target_dir=test_path, transform=test_transforms)
        train_loader = DataLoader(dataset=train_data, batch_size=train_batch, num_workers=0, shuffle=True)
        test_loader = DataLoader(dataset=test_data, batch_size=test_batch, num_workers=0, shuffle=False)
        return train_loader, test_loader, len(train_data), len(test_data)

    def train_model(train_loader, epochs=10, lr=0.001, callback=None):
        """微调训练ResNet34模型"""
        device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
        model = resnet34(num_classes=NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

        loss_fn = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        history = []

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            running_acc = 0.0
            batch_count = 0

            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                y_pred = model(batch_x)
                loss = loss_fn(y_pred, batch_y)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
                running_acc += (y_pred_class == batch_y).sum().item() / len(batch_y)
                batch_count += 1

            epoch_loss = running_loss / batch_count
            epoch_acc = running_acc / batch_count
            history.append({'epoch': epoch + 1, 'loss': round(epoch_loss, 4), 'acc': round(epoch_acc, 4)})

            if callback:
                callback(epoch + 1, epoch_loss, epoch_acc)

        torch.save(model.state_dict(), MODEL_PATH)

        return {
            'total_epochs': epochs,
            'final_loss': history[-1]['loss'],
            'final_acc': history[-1]['acc'],
            'history': history
        }
