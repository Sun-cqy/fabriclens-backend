import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 读取数据
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
log_with_mmspa = pd.read_csv(os.path.join(project_root, "checkpoints", "training_logs.csv"))
log_without_mmspa = pd.read_csv(os.path.join(project_root, "checkpoints", "training_logs_no_mmpsa.csv"))

# 只保留前30个epoch
log_with_mmspa = log_with_mmspa.iloc[:30]
log_without_mmspa = log_without_mmspa.iloc[:30]

# 创建分析结果目录
results_dir = os.path.join(project_root, "analysis_results")
os.makedirs(results_dir, exist_ok=True)

# 创建一个2x2的子图布局来显示所有Recall@K
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
recall_values = [1, 5, 10, 20]

# 绘制Recall@K对比图
for idx, k in enumerate(recall_values):
    row = idx // 2
    col = idx % 2
    ax = axes[row, col]
    
    ax.plot(log_with_mmspa['epoch'], log_with_mmspa[f'val_recall@{k}'], 'b-', linewidth=2, label='有MMSPA模块')
    ax.plot(log_without_mmspa['epoch'], log_without_mmspa[f'val_recall@{k}'], 'r--', linewidth=2, label='无MMSPA模块')
    
    # 添加网格和图例
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(fontsize=12)
    
    # 设置标题和标签
    ax.set_title(f'Recall@{k}对比', fontsize=16)
    ax.set_xlabel('训练轮次', fontsize=14)
    ax.set_ylabel(f'Recall@{k}', fontsize=14)
    
    # 设置Y轴范围，确保从0开始
    y_min = 0
    y_max = max(
        log_with_mmspa[f'val_recall@{k}'].max(),
        log_without_mmspa[f'val_recall@{k}'].max()
    ) * 1.1  # 增加10%的空间
    ax.set_ylim(y_min, y_max)
    
    # 添加平均值和最终值的标注
    avg_with = log_with_mmspa[f'val_recall@{k}'].mean()
    avg_without = log_without_mmspa[f'val_recall@{k}'].mean()
    final_with = log_with_mmspa[f'val_recall@{k}'].iloc[-1]
    final_without = log_without_mmspa[f'val_recall@{k}'].iloc[-1]
    
    improvement = (avg_with - avg_without) / avg_without * 100
    final_improvement = (final_with - final_without) / final_without * 100
    
    text_y_pos = y_max * 0.05  # 文本垂直位置
    ax.text(1, y_max * 0.9, f'平均值提升: {improvement:.2f}%', fontsize=10, 
            bbox=dict(facecolor='lightblue', alpha=0.5))
    ax.text(1, y_max * 0.8, f'最终值提升: {final_improvement:.2f}%', fontsize=10,
            bbox=dict(facecolor='lightblue', alpha=0.5))

# 设置总标题
fig.suptitle('有无MMSPA模块的Recall@K对比', fontsize=20)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留出空间

# 保存图表
output_path = os.path.join(results_dir, 'recall_combined_comparison.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"所有Recall@K对比图已合并保存到: {output_path}")

# 同时计算并打印性能对比统计
print("\n# Recall@K性能对比统计")
print("\n| 指标 | 有MMSPA(最终值) | 无MMSPA(最终值) | 提升百分比 | 有MMSPA(平均值) | 无MMSPA(平均值) | 平均提升百分比 |")
print("|------|--------------|--------------|-----------|--------------|--------------|--------------|")

for k in recall_values:
    final_with = log_with_mmspa[f'val_recall@{k}'].iloc[-1]
    final_without = log_without_mmspa[f'val_recall@{k}'].iloc[-1]
    avg_with = log_with_mmspa[f'val_recall@{k}'].mean()
    avg_without = log_without_mmspa[f'val_recall@{k}'].mean()
    
    final_improvement = (final_with - final_without) / final_without * 100
    avg_improvement = (avg_with - avg_without) / avg_without * 100
    
    print(f"| Recall@{k} | {final_with:.6f} | {final_without:.6f} | {final_improvement:.2f}% | {avg_with:.6f} | {avg_without:.6f} | {avg_improvement:.2f}% |")

# 收敛速度分析
print("\n# 收敛速度分析")
# 找到两个模型达到特定Recall@10值所需的轮次
target_values = [0.3, 0.4, 0.5, 0.6]

print("\n| 目标Recall@10 | 有MMSPA所需轮次 | 无MMSPA所需轮次 | 收敛速度提升 |")
print("|--------------|--------------|--------------|------------|")

for target in target_values:
    # 有MMSPA模型
    epochs_with = None
    for i, recall in enumerate(log_with_mmspa['val_recall@10']):
        if recall >= target:
            epochs_with = i + 1
            break
            
    # 无MMSPA模型
    epochs_without = None
    for i, recall in enumerate(log_without_mmspa['val_recall@10']):
        if recall >= target:
            epochs_without = i + 1
            break
    
    # 打印结果
    if epochs_with and epochs_without:
        improvement = (epochs_without - epochs_with) / epochs_without * 100
        print(f"| {target:.1f} | {epochs_with} | {epochs_without} | {improvement:.2f}% |")
    elif epochs_with and not epochs_without:
        print(f"| {target:.1f} | {epochs_with} | 未达到 | - |")
    elif not epochs_with and epochs_without:
        print(f"| {target:.1f} | 未达到 | {epochs_without} | - |")
    else:
        print(f"| {target:.1f} | 未达到 | 未达到 | - |") 