import matplotlib.pyplot as plt
import re

def parse_log(file_path):
    """解析日志文件，返回 epoch 和各项 loss 的列表"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 匹配 Epoch 编号及对应的 loss, cls, patch 数值 [cite: 1, 2, 4]
    pattern = r"Epoch (\d+)/100\s+loss=([\d\.]+)\s+cls=([\d\.]+)\s+patch=([\d\.]+)"
    matches = re.findall(pattern, content)
    
    data = {
        'epoch': [int(m[0]) for m in matches],
        'loss': [float(m[1]) for m in matches],
        'cls': [float(m[2]) for m in matches],
        'patch': [float(m[3]) for m in matches]
    }
    return data

# 1. 设置文件路径（请根据实际情况修改文件名）
file1 = 'distill_output_server/train_log.txt' 
file2 = 'distill_output_v2_s/train_log.txt'

data1 = parse_log(file1)
data2 = parse_log(file2)

# 2. 开始绘图
plt.figure(figsize=(12, 7))

# 定义颜色，确保两个文件对应的指标颜色一致
colors = {'loss': '#1f77b4', 'cls': '#ff7f0e', 'patch': '#2ca02c'}

# 绘制第一个文件 (实线 - Solid)
plt.plot(data1['epoch'], data1['loss'], label='distilled_v1: Total Loss', color=colors['loss'], linestyle='-', linewidth=2)
plt.plot(data1['epoch'], data1['cls'], label='distilled_v1: Cls Loss', color=colors['cls'], linestyle='-', linewidth=1.5)
plt.plot(data1['epoch'], data1['patch'], label='distilled_v1: Patch Loss', color=colors['patch'], linestyle='-', linewidth=1.5)

# 绘制第二个文件 (虚线 - Dashed)
plt.plot(data2['epoch'], data2['loss'], label='distilled_v2: Total Loss', color=colors['loss'], linestyle='--', linewidth=2)
plt.plot(data2['epoch'], data2['cls'], label='distilled_v2: Cls Loss', color=colors['cls'], linestyle='--', linewidth=1.5)
plt.plot(data2['epoch'], data2['patch'], label='distilled_v2: Patch Loss', color=colors['patch'], linestyle='--', linewidth=1.5)

# 3. 图表修饰
#plt.title('Comparison of Training Logs: Solid (Log1) vs Dashed (Log2)', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss Value', fontsize=12)
plt.grid(True, which='both', linestyle=':', alpha=0.5)

# 将图例放在外面，避免遮挡曲线
plt.legend(loc='upper right', framealpha=0.7, edgecolor='gray', fontsize='small')

plt.tight_layout()
plt.savefig('training_plot_overall.png')