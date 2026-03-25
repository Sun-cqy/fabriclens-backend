import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# 设置中文字体和学术标准绘图参数
plt.rcParams.update({
    'font.size': 11,
    'axes.linewidth': 0.8,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'legend.frameon': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

# 支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def create_extraction_time_chart():
    """创建特征提取时间对比图"""
    
    # 直接使用数据（根据您的原始图片数值）
    models = ['ResNet50', 'EfficientNet-B3', 'HomeNet', 'HomeNet-NoMMPSA']
    extraction_times = [0.29, 0.41, 0.30, 0.31]
    
    # 创建保存目录
    save_dir = 'academic_figures'
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制柱状图
    bars = ax.bar(models, extraction_times, 
                  color='#87CEEB', alpha=0.8, edgecolor='#4682B4', linewidth=1)
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, extraction_times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{value:.2f}', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')
    
    # 设置图表标题和标签
    ax.set_xlabel('模型', fontsize=12, fontweight='bold')
    ax.set_ylabel('平均特征提取时间 (毫秒/图像)', fontsize=12, fontweight='bold')
    ax.set_title('不同模型的特征提取时间对比', fontsize=14, fontweight='bold', pad=20)
    
    # 设置Y轴范围
    ax.set_ylim([0, 0.5])
    
    # 添加网格线
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, axis='y')
    ax.set_axisbelow(True)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(os.path.join(save_dir, 'extraction_time_comparison_fixed.pdf'), 
                bbox_inches='tight', pad_inches=0.1)
    plt.savefig(os.path.join(save_dir, 'extraction_time_comparison_fixed.png'), 
                dpi=300, bbox_inches='tight', pad_inches=0.1)
    
    plt.show()
    plt.close()
    
    print(f"特征提取时间对比图已保存到 {save_dir} 目录")
    print("文件包括:")
    print("- extraction_time_comparison_fixed.pdf")
    print("- extraction_time_comparison_fixed.png")
    
    # 打印数值确认
    print("\n模型性能数据:")
    for model, time in zip(models, extraction_times):
        print(f"{model}: {time:.2f} 毫秒/图像")

if __name__ == "__main__":
    create_extraction_time_chart()
    print("\n图表生成完成！")