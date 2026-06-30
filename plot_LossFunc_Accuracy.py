import json
import matplotlib.pyplot as plt
import os

def plot_and_save():
    # 1. 自动读取 train.py 生成的日志文件
    json_path = 'training_history.json'
    if not os.path.exists(json_path):
        print(f"❌ 找不到文件 {json_path}！请先运行 train.py 进行训练。")
        return

    with open(json_path, 'r') as f:
        history = json.load(f)

    # 从字典中提取数据
    train_loss = history['train_loss']
    val_loss   = history['val_loss']
    train_acc  = history['train_acc']
    val_acc    = history['val_acc']
    
    # 自动生成 X 轴轮数 (1 到 25)
    epochs = list(range(1, len(train_loss) + 1))

    # 2. 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows默认黑体
    plt.rcParams['axes.unicode_minus'] = False

    # os.makedirs('static/paper_plots', exist_ok=True)

    # -----------------------
    # 绘制 1：损失函数 (Loss) 曲线
    # -----------------------
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(epochs, train_loss, 'b-', marker='o', markevery=5, label='训练集损失 (Train Loss)', linewidth=2, markersize=5)
    plt.plot(epochs, val_loss, 'r-', marker='s', markevery=5, label='验证集损失 (Val Loss)', linewidth=2, markersize=5)
    
    plt.title('模型训练与验证损失曲线', fontsize=16)
    plt.xlabel('训练轮数 (Epoch)', fontsize=14)
    plt.ylabel('损失值 (Loss)', fontsize=14)
    # X轴刻度：每隔5轮显示一次刻度，避免太挤
    plt.xticks(range(0, len(epochs) + 1, 5)) 
    # plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12)
    
    loss_path = 'outputs_result/loss.png'
    plt.savefig(loss_path, bbox_inches='tight')
    plt.close()
    print(f"✅ 损失函数图已自动生成: {loss_path}")

    # -----------------------
    # 绘制 2：准确率 (Accuracy) 曲线
    # -----------------------
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(epochs, train_acc, 'g-', marker='o', markevery=5, label='训练集准确率 (Train Acc)', linewidth=2, markersize=5)
    plt.plot(epochs, val_acc, 'm-', marker='s', markevery=5, label='验证集准确率 (Val Acc)', linewidth=2, markersize=5)
    
    plt.title('模型训练与验证准确率曲线', fontsize=16)
    plt.xlabel('训练轮数 (Epoch)', fontsize=14)
    plt.ylabel('准确率 (%)', fontsize=14)
    plt.xticks(range(0, len(epochs) + 1, 5))
    plt.ylim(0, 105) 
    # plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=12)
    
    acc_path = 'outputs_result/acc.png'
    plt.savefig(acc_path, bbox_inches='tight')
    plt.close()
    print(f"✅ 准确率图已自动生成: {acc_path}")

if __name__ == '__main__':
    plot_and_save()