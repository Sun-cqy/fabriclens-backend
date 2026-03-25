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

# 创建一个2x1的子图布局来显示训练损失和验证损失
fig, axes = plt.subplots(2, 1, figsize=(12, 12))

# 1. 训练损失对比
ax = axes[0]
ax.plot(log_with_mmspa['epoch'], log_with_mmspa['train_loss'], 'b-', linewidth=2, label='有MMSPA模块')
ax.plot(log_without_mmspa['epoch'], log_without_mmspa['train_loss'], 'r--', linewidth=2, label='无MMSPA模块')

# 添加网格和图例
ax.grid(True, linestyle='--', alpha=0.7)
ax.legend(fontsize=12)

# 设置标题和标签
ax.set_title('训练损失对比', fontsize=16)
ax.set_xlabel('训练轮次', fontsize=14)
ax.set_ylabel('训练损失', fontsize=14)

# 添加平均值和最终值的标注
avg_with_train = log_with_mmspa['train_loss'].mean()
avg_without_train = log_without_mmspa['train_loss'].mean()
final_with_train = log_with_mmspa['train_loss'].iloc[-1]
final_without_train = log_without_mmspa['train_loss'].iloc[-1]

# 对于损失，负值表示改进
train_improvement = (avg_without_train - avg_with_train) / avg_without_train * 100
final_train_improvement = (final_without_train - final_with_train) / final_without_train * 100

# 获取Y轴范围用于放置文本
y_min, y_max = ax.get_ylim()
text_y_pos = y_min + (y_max - y_min) * 0.05

if final_train_improvement > 0:
    train_text = f'最终值改进: {final_train_improvement:.2f}%'
    train_color = 'green'
else:
    train_text = f'最终值降低: {abs(final_train_improvement):.2f}%'
    train_color = 'red'

ax.text(1, y_max - (y_max - y_min) * 0.1, train_text, fontsize=10,
        bbox=dict(facecolor=train_color, alpha=0.3))

# 2. 验证损失对比
ax = axes[1]
ax.plot(log_with_mmspa['epoch'], log_with_mmspa['val_loss'], 'b-', linewidth=2, label='有MMSPA模块')
ax.plot(log_without_mmspa['epoch'], log_without_mmspa['val_loss'], 'r--', linewidth=2, label='无MMSPA模块')

# 添加网格和图例
ax.grid(True, linestyle='--', alpha=0.7)
ax.legend(fontsize=12)

# 设置标题和标签
ax.set_title('验证损失对比', fontsize=16)
ax.set_xlabel('训练轮次', fontsize=14)
ax.set_ylabel('验证损失', fontsize=14)

# 添加平均值和最终值的标注
avg_with_val = log_with_mmspa['val_loss'].mean()
avg_without_val = log_without_mmspa['val_loss'].mean()
final_with_val = log_with_mmspa['val_loss'].iloc[-1]
final_without_val = log_without_mmspa['val_loss'].iloc[-1]

# 对于损失，负值表示改进
val_improvement = (avg_without_val - avg_with_val) / avg_without_val * 100
final_val_improvement = (final_without_val - final_with_val) / final_without_val * 100

# 获取Y轴范围用于放置文本
y_min, y_max = ax.get_ylim()
text_y_pos = y_min + (y_max - y_min) * 0.05

if final_val_improvement > 0:
    val_text = f'最终值改进: {final_val_improvement:.2f}%'
    val_color = 'green'
else:
    val_text = f'最终值降低: {abs(final_val_improvement):.2f}%'
    val_color = 'red'

ax.text(1, y_max - (y_max - y_min) * 0.1, val_text, fontsize=10,
        bbox=dict(facecolor=val_color, alpha=0.3))

# 设置总标题
fig.suptitle('有无MMSPA模块的损失对比', fontsize=20)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留出空间

# 保存图表
output_path = os.path.join(results_dir, 'loss_combined_comparison.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"损失对比图已合并保存到: {output_path}")

# 同时计算并打印性能对比统计
print("\n# 损失性能对比统计")
print("\n| 指标 | 有MMSPA(最终值) | 无MMSPA(最终值) | 差异 | 改进百分比 | 有MMSPA(平均值) | 无MMSPA(平均值) | 平均改进百分比 |")
print("|------|--------------|--------------|------|-----------|--------------|--------------|--------------|")

# 训练损失
print(f"| 训练损失 | {final_with_train:.6f} | {final_without_train:.6f} | {final_with_train-final_without_train:.6f} | {final_train_improvement:.2f}% | {avg_with_train:.6f} | {avg_without_train:.6f} | {train_improvement:.2f}% |")

# 验证损失
print(f"| 验证损失 | {final_with_val:.6f} | {final_without_val:.6f} | {final_with_val-final_without_val:.6f} | {final_val_improvement:.2f}% | {avg_with_val:.6f} | {avg_without_val:.6f} | {val_improvement:.2f}% |")

# 3. 分析不同阶段的损失变化趋势
print("\n# 不同训练阶段的损失变化趋势分析")

# 将训练过程分为早期、中期和晚期
early_epochs = 10
mid_epochs = 10
late_epochs = 10

# 早期阶段
early_with_train = log_with_mmspa['train_loss'].iloc[:early_epochs].mean()
early_without_train = log_without_mmspa['train_loss'].iloc[:early_epochs].mean()
early_train_diff = (early_without_train - early_with_train) / early_without_train * 100

early_with_val = log_with_mmspa['val_loss'].iloc[:early_epochs].mean()
early_without_val = log_without_mmspa['val_loss'].iloc[:early_epochs].mean()
early_val_diff = (early_without_val - early_with_val) / early_without_val * 100

# 中期阶段
mid_with_train = log_with_mmspa['train_loss'].iloc[early_epochs:early_epochs+mid_epochs].mean()
mid_without_train = log_without_mmspa['train_loss'].iloc[early_epochs:early_epochs+mid_epochs].mean()
mid_train_diff = (mid_without_train - mid_with_train) / mid_without_train * 100

mid_with_val = log_with_mmspa['val_loss'].iloc[early_epochs:early_epochs+mid_epochs].mean()
mid_without_val = log_without_mmspa['val_loss'].iloc[early_epochs:early_epochs+mid_epochs].mean()
mid_val_diff = (mid_without_val - mid_with_val) / mid_without_val * 100

# 晚期阶段
late_with_train = log_with_mmspa['train_loss'].iloc[early_epochs+mid_epochs:].mean()
late_without_train = log_without_mmspa['train_loss'].iloc[early_epochs+mid_epochs:].mean()
late_train_diff = (late_without_train - late_with_train) / late_without_train * 100

late_with_val = log_with_mmspa['val_loss'].iloc[early_epochs+mid_epochs:].mean()
late_without_val = log_without_mmspa['val_loss'].iloc[early_epochs+mid_epochs:].mean()
late_val_diff = (late_without_val - late_with_val) / late_without_val * 100

print("\n| 训练阶段 | 训练损失差异 | 训练损失改进 | 验证损失差异 | 验证损失改进 |")
print("|---------|------------|------------|------------|------------|")
print(f"| 早期(1-{early_epochs}) | {early_with_train-early_without_train:.6f} | {early_train_diff:.2f}% | {early_with_val-early_without_val:.6f} | {early_val_diff:.2f}% |")
print(f"| 中期({early_epochs+1}-{early_epochs+mid_epochs}) | {mid_with_train-mid_without_train:.6f} | {mid_train_diff:.2f}% | {mid_with_val-mid_without_val:.6f} | {mid_val_diff:.2f}% |")
print(f"| 晚期({early_epochs+mid_epochs+1}-{early_epochs+mid_epochs+late_epochs}) | {late_with_train-late_without_train:.6f} | {late_train_diff:.2f}% | {late_with_val-late_without_val:.6f} | {late_val_diff:.2f}% |") 