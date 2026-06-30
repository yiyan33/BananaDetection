# evaluate.py
import torch
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import torch.nn as nn
import json

def evaluate_on_test():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. 同样的预处理
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. 加载 Test 数据集
    test_dataset = datasets.ImageFolder('dataset/test', data_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 3. 加载模型结构
    class_names = test_dataset.classes
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names)) # 4分类
    
    # 4. 加载训练好的权重
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        print("模型加载成功")
    else:
        print("未找到模型文件，请先运行 train.py")
        return

    model = model.to(device)
    model.eval()

    # 5. 开始预测
    correct = 0
    total = 0
    
    # 这里可以加入混淆矩阵的统计逻辑
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = 100 * correct / total
    print(f'在测试集上的最终准确率: {acc:.2f}%')
    
    # 提示：写论文时，可以用 all_preds 和 all_labels 画出混淆矩阵

if __name__ == '__main__':
    evaluate_on_test()