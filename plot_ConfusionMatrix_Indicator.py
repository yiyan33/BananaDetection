import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import numpy as np
import os

# 1. 基础设置
data_dir = 'dataset/test' 
model_path = 'best_model.pth'

# 类别中文映射 (请确保顺序与文件夹字母顺序一致)
class_names_en = ['over ripe', 'ripe', 'rotten', 'unripe']
class_names_cn = ['过熟', '适熟', '腐烂', '未熟']

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False    

def evaluate_and_plot():
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型文件 {model_path}，请先训练模型！")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"正在使用 {device} 进行评估...")

    # 2. 数据处理与加载
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(data_dir, data_transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    # 3. 加载模型
    try:
        from torchvision.models import ResNet18_Weights
        model = models.resnet18(weights=None)
    except:
        model = models.resnet18(pretrained=False)
        
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names_en))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 4. 获取预测结果
    all_preds = []
    all_labels =[]
    print("开始对验证集进行推理，请稍候...")
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # os.makedirs('outputs_result', exist_ok=True)

    # ==========================================
    # 图表 1：绘制混淆矩阵 (Confusion Matrix)
    # ==========================================
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6), dpi=300)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names_cn, yticklabels=class_names_cn,
                annot_kws={"size": 14})
    plt.title('香蕉成熟度分类混淆矩阵', fontsize=16)
    plt.ylabel('真实类别 (True Label)', fontsize=14)
    plt.xlabel('预测类别 (Predicted Label)', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    cm_path = 'outputs_result/confusion_matrix.png'
    plt.savefig(cm_path, bbox_inches='tight')
    plt.close()
    print(f"✅ 混淆矩阵图已保存至: {cm_path}")

    # ==========================================
    # 图表 2：绘制各项评估指标柱状图
    # ==========================================
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None)
    
    # 将数据转为百分比
    precision = np.round(precision * 100, 2)
    recall = np.round(recall * 100, 2)
    f1 = np.round(f1 * 100, 2)

    x = np.arange(len(class_names_cn))  # 类别位置
    width = 0.25  # 柱子宽度

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    rects1 = ax.bar(x - width, precision, width, label='精确率 (Precision)', color='#5D9CEC')
    rects2 = ax.bar(x, recall, width, label='召回率 (Recall)', color='#48CFAD')
    rects3 = ax.bar(x + width, f1, width, label='F1分数 (F1-Score)', color='#FFCE54')

    ax.set_ylabel('百分比 (%)', fontsize=14)
    ax.set_title('各类别评估指标对比图', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names_cn, fontsize=12)
    ax.set_ylim(0, 110)
    ax.legend(loc='lower right', fontsize=12)
    # ax.grid(axis='y', linestyle='--', alpha=0.7)

    # 在柱子上标上数字
    for rects in[rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 向上偏移3个像素
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    metrics_path = 'outputs_result/metrics_bar.png'
    plt.savefig(metrics_path, bbox_inches='tight')
    plt.close()
    print(f"✅ 评估指标柱状图已保存至: {metrics_path}")

if __name__ == '__main__':
    evaluate_and_plot()