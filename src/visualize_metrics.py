import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import glob

# 获取项目根目录的绝对路径
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def plot_recall_precision_curves(results_file, save_dir='figures'):
    """绘制Recall@K和Precision@K曲线"""
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 检查文件是否存在
    results_path = os.path.abspath(results_file)
    if not os.path.exists(results_path):
        print(f"错误: 找不到结果文件 '{results_path}'")
        
        # 尝试在当前目录查找CSV文件
        csv_files = glob.glob("*.csv")
        
        # 尝试在项目根目录查找CSV文件
        root_csv_files = glob.glob(os.path.join(PROJECT_ROOT, "*.csv"))
        
        # 尝试在results目录查找CSV文件
        os.makedirs(RESULTS_DIR, exist_ok=True)
        results_csv_files = glob.glob(os.path.join(RESULTS_DIR, "*.csv"))
        
        # 尝试在src目录查找CSV文件
        src_csv_files = glob.glob(os.path.join(PROJECT_ROOT, "src", "*.csv"))
        
        # 合并所有找到的CSV文件
        all_csv_files = csv_files + root_csv_files + results_csv_files + src_csv_files
        
        if all_csv_files:
            print(f"在以下位置找到CSV文件:")
            for i, file in enumerate(all_csv_files, 1):
                print(f"{i}. {file}")
            print(f"\n你可以指定其中一个文件，例如: --results_file {all_csv_files[0]}")
        else:
            print("未在任何位置找到CSV文件。请先运行baseline_evaluation.py生成结果文件。")
            print("命令示例: python baseline_evaluation.py --model_type resnet50 --model_path \"\" --results_file results_resnet50.csv")
        return False
    
    # 加载结果数据
    try:
        df = pd.read_csv(results_path)
        print(f"成功加载结果文件: {results_path}")
        print(f"文件包含以下模型: {df['model'].unique()}")
    except Exception as e:
        print(f"无法读取结果文件: {str(e)}")
        return False
    
    # 根据模型类型分组
    models = df['model'].unique()
    
    # 设置颜色和标记
    colors = ['blue', 'red', 'green', 'purple']
    markers = ['o', 's', '^', 'D']
    
    # 创建Recall@K曲线图
    plt.figure(figsize=(10, 6))
    
    for i, model in enumerate(models):
        model_data = df[df['model'] == model]
        plt.plot(model_data['k'], model_data['recall'] * 100, 
                 marker=markers[i % len(markers)], 
                 color=colors[i % len(colors)], 
                 label=model)
    
    plt.xlabel('K值')
    plt.ylabel('召回率 (%)')
    plt.title('不同模型的Recall@K对比')
    plt.legend()
    plt.grid(True)
    plt.xticks(df['k'].unique())
    plt.savefig(os.path.join(save_dir, 'recall_at_k.png'), dpi=300)
    plt.close()
    print(f"保存Recall@K曲线图到 {os.path.join(save_dir, 'recall_at_k.png')}")
    
    # 创建Precision@K曲线图
    plt.figure(figsize=(10, 6))
    
    for i, model in enumerate(models):
        model_data = df[df['model'] == model]
        plt.plot(model_data['k'], model_data['precision'] * 100, 
                 marker=markers[i % len(markers)], 
                 color=colors[i % len(colors)], 
                 label=model)
    
    plt.xlabel('K值')
    plt.ylabel('精确率 (%)')
    plt.title('不同模型的Precision@K对比')
    plt.legend()
    plt.grid(True)
    plt.xticks(df['k'].unique())
    plt.savefig(os.path.join(save_dir, 'precision_at_k.png'), dpi=300)
    plt.close()
    print(f"保存Precision@K曲线图到 {os.path.join(save_dir, 'precision_at_k.png')}")
    
    # 创建结果表格
    table_df = df.pivot_table(index='model', columns='k', values=['recall', 'precision'])
    table_df.to_csv(os.path.join(save_dir, 'metrics_table.csv'))
    print(f"保存指标表格到 {os.path.join(save_dir, 'metrics_table.csv')}")
    
    return True

def create_comparison_table(results_file, save_dir='figures'):
    """创建模型性能对比表格"""
    # 检查文件是否存在
    results_path = os.path.abspath(results_file)
    if not os.path.exists(results_path):
        print(f"错误: 找不到结果文件 '{results_path}'")
        return False
    
    # 加载结果数据
    try:
        df = pd.read_csv(results_path)
    except Exception as e:
        print(f"无法读取结果文件: {str(e)}")
        return False
    
    # 创建一个性能对比表格
    comparison_df = df.pivot_table(
        index='model', 
        columns='k', 
        values=['recall', 'precision']
    )
    
    # 格式化表格，将数值转为百分比
    formatted_df = comparison_df.copy()
    for col in comparison_df.columns:
        formatted_df[col] = (comparison_df[col] * 100).round(1).astype(str) + '%'
    
    # 保存表格
    os.makedirs(save_dir, exist_ok=True)
    formatted_df.to_csv(os.path.join(save_dir, 'model_comparison.csv'))
    formatted_df.to_html(os.path.join(save_dir, 'model_comparison.html'))
    
    print(f"模型对比表格已保存到 {os.path.join(save_dir, 'model_comparison.csv')}")
    return True

def find_results_files():
    """查找当前目录和子目录中的评估结果文件"""
    results_files = []
    
    # 查找当前目录中的CSV文件
    for file in glob.glob("*.csv"):
        try:
            # 尝试读取并检查是否包含必要的列
            df = pd.read_csv(file)
            if all(col in df.columns for col in ['k', 'recall', 'precision', 'model']):
                results_files.append(file)
        except:
            pass
    
    # 查找项目根目录中的CSV文件
    for file in glob.glob(os.path.join(PROJECT_ROOT, "*.csv")):
        try:
            df = pd.read_csv(file)
            if all(col in df.columns for col in ['k', 'recall', 'precision', 'model']):
                results_files.append(file)
        except:
            pass
    
    # 查找结果目录中的CSV文件
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for file in glob.glob(os.path.join(RESULTS_DIR, "*.csv")):
        try:
            df = pd.read_csv(file)
            if all(col in df.columns for col in ['k', 'recall', 'precision', 'model']):
                results_files.append(file)
        except:
            pass
    
    # 查找src目录中的CSV文件
    for file in glob.glob(os.path.join(PROJECT_ROOT, "src", "*.csv")):
        try:
            df = pd.read_csv(file)
            if all(col in df.columns for col in ['k', 'recall', 'precision', 'model']):
                results_files.append(file)
        except:
            pass
    
    return results_files

def plot_time_performance(results_file, save_dir='figures'):
    """绘制模型的时间性能指标图表"""
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 检查文件是否存在
    results_path = os.path.abspath(results_file)
    if not os.path.exists(results_path):
        print(f"错误: 找不到结果文件 '{results_path}'")
        return False
    
    # 加载结果数据
    try:
        df = pd.read_csv(results_path)
        print(f"成功加载结果文件以分析时间性能: {results_path}")
    except Exception as e:
        print(f"无法读取结果文件: {str(e)}")
        return False
    
    # 获取唯一的模型名称
    models = df['model'].unique()
    
    # 为每个模型提取时间性能指标
    # 使用每个模型的第一行数据，因为时间指标对于同一模型的所有K值都是相同的
    performance_df = df.drop_duplicates(subset=['model'])[['model', 'avg_extraction_time_ms', 'avg_search_time_ms']]
    
    # 设置图表样式
    plt.style.use('ggplot')
    
    # 绘制特征提取时间对比图
    plt.figure(figsize=(10, 6))
    bars = plt.bar(performance_df['model'], performance_df['avg_extraction_time_ms'], color='skyblue')
    
    # 在柱状图上添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.2f}',
                 ha='center', va='bottom', rotation=0)
    
    plt.xlabel('模型')
    plt.ylabel('平均特征提取时间 (毫秒/图像)')
    plt.title('不同模型的特征提取时间对比')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'extraction_time_comparison.png'), dpi=300)
    plt.close()
    print(f"保存特征提取时间对比图到 {os.path.join(save_dir, 'extraction_time_comparison.png')}")
    
    # 绘制检索响应时间对比图
    plt.figure(figsize=(10, 6))
    bars = plt.bar(performance_df['model'], performance_df['avg_search_time_ms'], color='salmon')
    
    # 在柱状图上添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                 f'{height:.4f}',
                 ha='center', va='bottom', rotation=0)
    
    plt.xlabel('模型')
    plt.ylabel('平均检索响应时间 (毫秒/查询)')
    plt.title('不同模型的检索响应时间对比')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'search_time_comparison.png'), dpi=300)
    plt.close()
    print(f"保存检索响应时间对比图到 {os.path.join(save_dir, 'search_time_comparison.png')}")
    
    # 创建时间性能对比表格
    performance_df.to_csv(os.path.join(save_dir, 'time_performance_comparison.csv'), index=False)
    print(f"保存时间性能对比表格到 {os.path.join(save_dir, 'time_performance_comparison.csv')}")
    
    return True

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='可视化评价指标')
    parser.add_argument('--results_file', type=str, default='results_resnet50.csv',
                        help='评估结果CSV文件路径')
    parser.add_argument('--save_dir', type=str, default='figures',
                        help='图表保存目录')
    parser.add_argument('--find_files', action='store_true',
                        help='查找当前目录下的评估结果文件')
    
    args = parser.parse_args()
    
    # 显示当前工作目录
    print(f"当前工作目录: {os.getcwd()}")
    print(f"项目根目录: {PROJECT_ROOT}")
    
    # 查找评估结果文件
    if args.find_files:
        results_files = find_results_files()
        if results_files:
            print("找到以下评估结果文件:")
            for i, file in enumerate(results_files, 1):
                print(f"{i}. {file}")
            print("\n你可以使用以下命令来可视化其中一个文件:")
            print(f"python {__file__} --results_file {results_files[0]}")
        else:
            print("未找到任何评估结果文件。请先运行baseline_evaluation.py生成结果文件。")
            print("命令示例: python baseline_evaluation.py --model_type resnet50 --model_path \"\" --results_file results_resnet50.csv")
        return
    
    # 执行可视化
    if plot_recall_precision_curves(args.results_file, args.save_dir):
        create_comparison_table(args.results_file, args.save_dir)
        # 新增：绘制时间性能指标
        plot_time_performance(args.results_file, args.save_dir)

if __name__ == "__main__":
    main() 