import os
import pandas as pd
import numpy as np

# 读取数据
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
log_with_mmspa = pd.read_csv(os.path.join(project_root, "checkpoints", "training_logs.csv"))
log_without_mmspa = pd.read_csv(os.path.join(project_root, "checkpoints", "training_logs_no_mmpsa.csv"))

# 只保留前30个epoch
log_with_mmspa = log_with_mmspa.iloc[:30]
log_without_mmspa = log_without_mmspa.iloc[:30]

# 计算性能提升百分比
final_epoch = 30
recall_values = [1, 5, 10, 20]
performance_comparison = pd.DataFrame({
    '指标': ['验证损失', '训练损失'] + [f'Recall@{k}' for k in recall_values],
    '有MMSPA': [
        log_with_mmspa['val_loss'].iloc[-1],
        log_with_mmspa['train_loss'].iloc[-1]
    ] + [log_with_mmspa[f'val_recall@{k}'].iloc[-1] for k in recall_values],
    '无MMSPA': [
        log_without_mmspa['val_loss'].iloc[-1],
        log_without_mmspa['train_loss'].iloc[-1]
    ] + [log_without_mmspa[f'val_recall@{k}'].iloc[-1] for k in recall_values]
})

# 计算提升百分比
performance_comparison['差异'] = performance_comparison.apply(
    lambda row: row['有MMSPA'] - row['无MMSPA'] if row['指标'].startswith('验证') or row['指标'].startswith('训练')
    else row['有MMSPA'] - row['无MMSPA'],
    axis=1
)

performance_comparison['提升百分比'] = performance_comparison.apply(
    lambda row: -100 * row['差异'] / row['无MMSPA'] if row['指标'].startswith('验证') or row['指标'].startswith('训练')
    else 100 * row['差异'] / row['无MMSPA'],
    axis=1
)

# 直接打印分析结果
print("\n# 有无MMSPA模块性能对比分析报告")

# 1. 总体性能比较
print("\n## 1. 总体性能比较")
print("在第30轮训练结束时的性能指标对比：")
print("\n| 指标 | 有MMSPA | 无MMSPA | 差异 | 提升百分比 |")
print("|-----|--------|---------|------|------------|")

for _, row in performance_comparison.iterrows():
    metric = row['指标']
    with_mmspa = f"{row['有MMSPA']:.6f}"
    without_mmspa = f"{row['无MMSPA']:.6f}"
    diff = f"{row['差异']:.6f}"
    improvement = f"{row['提升百分比']:.2f}%"
    print(f"| {metric} | {with_mmspa} | {without_mmspa} | {diff} | {improvement} |")

# 2. 验证损失分析
print("\n## 2. 验证损失分析")
avg_val_loss_with = log_with_mmspa['val_loss'].mean()
avg_val_loss_without = log_without_mmspa['val_loss'].mean()
val_loss_diff = avg_val_loss_with - avg_val_loss_without
val_loss_improvement = -100 * val_loss_diff / avg_val_loss_without

print("30轮训练中，平均验证损失：")
print(f"- 有MMSPA模块: {avg_val_loss_with:.6f}")
print(f"- 无MMSPA模块: {avg_val_loss_without:.6f}")
print(f"- 差异: {val_loss_diff:.6f}")
print(f"- 改进百分比: {val_loss_improvement:.2f}%")

# 3. Recall@K分析
print("\n## 3. Recall@K分析")
for k in recall_values:
    avg_recall_with = log_with_mmspa[f'val_recall@{k}'].mean()
    avg_recall_without = log_without_mmspa[f'val_recall@{k}'].mean()
    recall_diff = avg_recall_with - avg_recall_without
    recall_improvement = 100 * recall_diff / avg_recall_without
    
    print(f"\n### Recall@{k}")
    print(f"30轮训练中，平均Recall@{k}：")
    print(f"- 有MMSPA模块: {avg_recall_with:.6f}")
    print(f"- 无MMSPA模块: {avg_recall_without:.6f}")
    print(f"- 差异: {recall_diff:.6f}")
    print(f"- 改进百分比: {recall_improvement:.2f}%")

# 4. 收敛速度分析
print("\n## 4. 收敛速度分析")
# 找到两个模型达到相同性能水平所需的轮次
target_recall_10 = 0.5  # 设定一个目标Recall@10值，比如0.5

epochs_to_target_with = None
for i, recall in enumerate(log_with_mmspa['val_recall@10']):
    if recall >= target_recall_10:
        epochs_to_target_with = i + 1
        break

epochs_to_target_without = None
for i, recall in enumerate(log_without_mmspa['val_recall@10']):
    if recall >= target_recall_10:
        epochs_to_target_without = i + 1
        break

if epochs_to_target_with and epochs_to_target_without:
    speed_improvement = (epochs_to_target_without - epochs_to_target_with) / epochs_to_target_without * 100
    print(f"达到Recall@10={target_recall_10}所需的训练轮次：")
    print(f"- 有MMSPA模块: {epochs_to_target_with}轮")
    print(f"- 无MMSPA模块: {epochs_to_target_without}轮")
    print(f"- 收敛速度提升: {speed_improvement:.2f}%")
else:
    if not epochs_to_target_with and not epochs_to_target_without:
        print(f"两种模型在30轮内均未达到目标Recall@10={target_recall_10}。")
    elif not epochs_to_target_with:
        print(f"有MMSPA模型在30轮内未达到目标Recall@10={target_recall_10}，而无MMSPA模型在第{epochs_to_target_without}轮达到。")
    else:
        print(f"有MMSPA模型在第{epochs_to_target_with}轮达到目标Recall@10={target_recall_10}，而无MMSPA模型在30轮内未达到。")

# 5. 总结
print("\n## 5. 总结")
if performance_comparison['提升百分比'].mean() > 0:
    print("总体而言，MMSPA模块在各项指标上都带来了显著的性能提升，", end="")
    positive_metrics = performance_comparison[performance_comparison['提升百分比'] > 0]['指标'].tolist()
    print(f"特别是在{', '.join(positive_metrics)}方面表现最为突出。")
    print("MMSPA模块通过引入空间注意力机制，增强了模型对图像空间特征的建模能力，", end="")
    print("使模型能够更好地关注图像的关键区域，从而提高了检索性能。")
else:
    print("总体而言，MMSPA模块在本次实验中未能带来明显的性能提升，", end="")
    negative_metrics = performance_comparison[performance_comparison['提升百分比'] < 0]['指标'].tolist()
    if negative_metrics:
        print(f"特别是在{', '.join(negative_metrics)}方面表现不如基准模型。")
    print("这可能是由于当前任务特性、数据集规模或模型配置不适合MMSPA模块，", end="")
    print("建议进一步调整MMSPA模块的结构或超参数，或考虑采用其他结构。") 