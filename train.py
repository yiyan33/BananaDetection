# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import os
import copy
import time
import json

def train_model():
    # 1. 基础配置
    data_dir = 'dataset'  # 数据集根目录
    batch_size = 32
    num_epochs = 120       # 训练轮数，显卡好可以加大

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':[], 'val_acc':[]
    }

    input_size = 224
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. 数据预处理与增强
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(), # 随机翻转，增加数据多样性
            transforms.RandomRotation(15),     # 随机旋转
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'valid': transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 3. 加载数据集
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                      for x in ['train', 'valid']}
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=0)
                   for x in ['train', 'valid']}
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
    class_names = image_datasets['train'].classes
    
    # 打印类别映射关系（重要！用于后端识别）
    # ImageFolder 默认按字母顺序排序：over ripe -> 0, ripe -> 1, rotten -> 2, unripe -> 3
    print(f"检测到的类别: {class_names}")
    print(f"类别索引映射: {image_datasets['train'].class_to_idx}")
    
    # 保存类别映射到文件，供app.py使用
    with open('class_indices.json', 'w') as f:
        json.dump(image_datasets['train'].class_to_idx, f)

    # 4. 定义模型 (ResNet18)
    model = models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    # 修改最后一层为4分类
    model.fc = nn.Linear(num_ftrs, len(class_names)) 
    model = model.to(device)

    # 5. 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    
    # 6. 训练循环
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        # 每个epoch都有 训练 和 验证 两个阶段
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # 批次读取数据
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # 【新增】将当前轮次的数据存入字典
            # 注意：epoch_acc 是 tensor，需要用 .item() 转为普通的 Python 浮点数，并乘以 100 变成百分比
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item() * 100)
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item() * 100)

            # 如果是验证阶段，且准确率创新高，则保存模型
            if phase == 'valid' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'best_model.pth')
                print('-> Best model saved!')

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')

    # 【新增】训练结束后，把记录的数据写入 json 文件
    with open('training_history.json', 'w') as f:
        json.dump(history, f)
    print("✅ 训练过程指标已自动保存至 training_history.json")

if __name__ == '__main__':
    train_model()