import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# 1. 设置标签（必须严格按照 dataset/train 下文件夹名字母顺序排列）
CLASSES = ['over ripe', 'ripe', 'rotten', 'unripe'] 
CLASS_TRANSLATION = {
    'over ripe': '过熟', 'ripe': '适熟', 'rotten': '腐烂', 'unripe': '未熟'
}

# 2. 加载模型
device = torch.device("cpu")
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()

# 3. 预测函数
def predict(img_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_p, top_class = probabilities.topk(1, dim=1)
        
        label_en = CLASSES[top_class.item()]
        label_cn = CLASS_TRANSLATION[label_en]
        conf = top_p.item() * 100
        print(f"图片: {img_path} -> 预测: {label_cn} ({label_en}), 置信度: {conf:.2f}%")

# 4. 找几张图测一下
if __name__ == '__main__':
    # 替换成你电脑里随便一张香蕉图片的路径
    predict('dataset\\test\\rotten\\musa-acuminata-banana-8bf8a271-394a-11ec-840a-d8c4975e38aa_jpg.rf.35847004d4e45a415d1c05c519960e45.jpg')