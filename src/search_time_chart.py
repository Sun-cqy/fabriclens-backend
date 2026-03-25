import matplotlib.pyplot as plt
import os

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据（根据您的图片数值）
models = ['ResNet50', 'EfficientNet-B3', 'HomeNet', 'HomeNet-NoMMPSA']
search_times = [0.0356, 0.0223, 0.0305, 0.0185]

# 创建图表
plt.figure(figsize=(10, 6))
bars = plt.bar(models, search_times, color='#FA8072', alpha=0.8, edgecolor='#DC143C')

# 添加数值标签
for bar, value in zip(bars, search_times):
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
             f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

# 设置标题和标签
plt.xlabel('模型', fontsize=12, fontweight='bold')
plt.ylabel('平均检索响应时间 (毫秒/查询)', fontsize=12, fontweight='bold')
plt.title('不同模型的检索响应时间对比', fontsize=14, fontweight='bold')
plt.ylim(0, 0.04)
plt.grid(True, alpha=0.3, axis='y')

# 保存
os.makedirs('academic_figures', exist_ok=True)
plt.savefig('academic_figures/search_time_chart.png', dpi=300, bbox_inches='tight')
plt.savefig('academic_figures/search_time_chart.pdf', bbox_inches='tight')
plt.show()

print("检索响应时间对比图已保存到 academic_figures 目录")
print("\n模型检索性能数据:")
for model, time in zip(models, search_times):
    print(f"{model}: {time:.4f} 毫秒/查询")