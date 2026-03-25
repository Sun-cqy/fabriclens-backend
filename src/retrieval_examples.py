import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import faiss
from torchvision import transforms
from baseline_evaluation import Evaluator

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class RetrievalVisualizer:
    def __init__(self, model_path, img_dir, test_csv, device='cuda'):
        self.model_path = model_path
        self.img_dir = img_dir
        self.test_csv = test_csv
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 初始化评估器
        self.evaluator = Evaluator(
            model_path=model_path,
            img_dir=img_dir,
            test_csv=test_csv,
            device=self.device,
            batch_size=64,
            model_type='home_textile_net'
        )
        
        # 加载测试集数据
        self.test_df = pd.read_csv(test_csv)
        
        # 提取所有图像的特征
        self.features, self.labels, _ = self.evaluator.extract_features()
        
        # 构建索引
        self.index, _ = self.evaluator.build_index(self.features)
        
        # 预处理转换
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def visualize_retrieval_examples(self, query_indices, k=5, save_dir=None):
        """可视化检索示例"""
        # 确保保存路径是项目后端文件夹下的figures目录
        if save_dir is None:
            # 获取项目根目录的绝对路径
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            save_dir = os.path.join(project_root, "figures", f"retrieval_examples_top{k}")
        
        os.makedirs(save_dir, exist_ok=True)
        
        for idx, query_idx in enumerate(query_indices):
            # 获取查询图像路径和标签
            query_img_path = self.test_df.iloc[query_idx]['processed_path']
            query_label = self.labels[query_idx]
            
            # 获取查询特征
            query_feature = self.features[query_idx:query_idx+1]
            
            # 搜索最相似的K个结果
            distances, indices = self.index.search(query_feature, k+1)  # +1 因为第一个是查询本身
            
            # 移除第一个（查询本身）
            result_indices = indices[0][1:]
            result_distances = distances[0][1:]
            
            # 加载图像
            query_img = Image.open(query_img_path).convert('RGB')
            result_imgs = []
            result_paths = []
            result_labels = []
            
            for res_idx in result_indices:
                img_path = self.test_df.iloc[res_idx]['processed_path']
                result_imgs.append(Image.open(img_path).convert('RGB'))
                result_paths.append(img_path)
                result_labels.append(self.labels[res_idx])
            
            # 创建图表 - 根据k值调整图表大小和布局
            if k > 15:
                # 对于非常多的结果（如20），使用4行，每行5个或6个
                rows = 4
                cols = 6  # 前三行5个，加上查询图像
                fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
                axes = axes.flatten()
            elif k > 9:
                # 对于较多的结果（如10-15），使用3行
                rows = 3
                cols = (k + 1) // rows + 1  # 确保能放下查询图像和所有结果
                fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
                axes = axes.flatten()
            elif k > 5:
                # 对于中等数量的结果（如6-9），使用2行
                rows = 2
                cols = (k + 1) // rows + ((k + 1) % rows > 0)  # 向上取整，确保能放下所有图像
                fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
                axes = axes.flatten()
            elif k > 1:
                # 对于少量结果（如2-5），使用1行
                fig, axes = plt.subplots(1, k+1, figsize=(min(15, (k+1) * 3), 3))
            else:
                # 特殊情况：只有1个结果
                fig, axes = plt.subplots(1, 2, figsize=(6, 3))  # 2个子图:查询+结果
            
            # 显示查询图像
            axes[0].imshow(query_img)
            axes[0].set_title(f'查询: 类别 {query_label}')
            axes[0].axis('off')
            
            # 显示结果图像
            for i, (img, label, dist) in enumerate(zip(result_imgs, result_labels, result_distances)):
                axes[i+1].imshow(img)
                
                # 计算相似度分数
                similarity = 1 - dist/2
                
                # 根据相似度设置颜色（绿色>=0.8，红色<0.8）
                if similarity >= 0.8:
                    color = 'green'
                else:
                    color = 'red'
                
                # 添加正确/错误标记
                correct_mark = '✓' if label == query_label else '✗'
                
                title_text = f'结果 {i+1}: 类别 {label}\n相似度: {similarity:.2f} {correct_mark}'
                axes[i+1].set_title(title_text, color=color)
                axes[i+1].axis('off')
            
            # 隐藏未使用的轴（仅当axes是NumPy数组时）
            if isinstance(axes, np.ndarray) and len(axes) > len(result_imgs) + 1:
                for i in range(len(result_imgs) + 1, len(axes)):
                    axes[i].axis('off')
            
            plt.tight_layout()
            
            # 使用更清晰的文件命名方式
            filename = f'example{idx+1}_top{k}.png'  # 例如：example1_top5.png
            plt.savefig(os.path.join(save_dir, filename), dpi=300)
            plt.close()
            
            # 打印结果信息
            print(f"查询 {idx+1} (类别 {query_label}):")
            for i, (label, dist) in enumerate(zip(result_labels, result_distances)):
                similarity = 1 - dist/2
                correct = '✓' if label == query_label else '✗'
                color_text = "高相似度" if similarity >= 0.8 else "低相似度"
                print(f"  结果 {i+1}: 类别 {label}, 相似度: {similarity:.2f} {correct} ({color_text})")
            print()
        
        print(f"检索示例已保存到 {save_dir} 目录")
    
    def select_diverse_queries(self, num_queries=5):
        """选择具有代表性的查询样本"""
        # 按类别分组
        class_samples = {}
        for i, label in enumerate(self.labels):
            if label not in class_samples:
                class_samples[label] = []
            class_samples[label].append(i)
        
        # 选择不同类别的样本
        selected_indices = []
        selected_classes = np.random.choice(list(class_samples.keys()), 
                                          size=min(num_queries, len(class_samples)), 
                                          replace=False)
        
        for cls in selected_classes:
            # 从每个类别中随机选择一个样本
            selected_indices.append(np.random.choice(class_samples[cls]))
        
        return selected_indices

if __name__ == "__main__":
    # 获取项目根目录的绝对路径
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # 创建可视化器
    visualizer = RetrievalVisualizer(
        model_path=os.path.join(PROJECT_ROOT, 'checkpoints/best.pth'),
        img_dir='D:/fabriclens-img',
        test_csv=os.path.join(PROJECT_ROOT, 'dataset/basic_test_processed.csv')
    )
    
    # 选择1张具有代表性的查询样本
    query_indices = visualizer.select_diverse_queries(num_queries=5)
    
    # 可视化Top-1检索示例
    visualizer.visualize_retrieval_examples(query_indices, k=1)
    
    # 可视化Top-5检索示例
    visualizer.visualize_retrieval_examples(query_indices, k=5)
    
    # 可视化Top-10检索示例
    visualizer.visualize_retrieval_examples(query_indices, k=10)
    
    # 可视化Top-20检索示例
    visualizer.visualize_retrieval_examples(query_indices, k=20) 