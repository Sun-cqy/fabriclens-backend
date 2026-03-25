import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import faiss
import logging
import argparse
import pandas as pd
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from torch.utils.data import DataLoader

from models import HomeTextileNet
from datasets import create_dataloaders

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(
        self,
        model_path: str,
        img_dir: str,
        test_csv: str,
        device: torch.device,
        batch_size: int = 32,
        num_workers: int = 4,
        use_amp: bool = True
    ):
        self.model_path = model_path
        self.img_dir = img_dir
        self.test_csv = test_csv
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_amp = use_amp
        
        # 加载模型
        self.model = self._load_model()
        
        # 加载数据集
        _, _, self.test_loader = create_dataloaders(
            train_csv='dataset/basic_train_processed.csv',
            val_csv='dataset/basic_val_processed.csv',
            test_csv=test_csv,
            img_dir=img_dir,
            batch_size=batch_size,
            num_workers=num_workers
        )
        
        # 获取类别信息
        self.class_to_samples = self._get_class_to_samples()
        
    def _load_model(self) -> torch.nn.Module:
        """加载训练好的模型"""
        logger.info(f"加载模型: {self.model_path}")
        
        # 初始化模型
        model = HomeTextileNet(embedding_dim=512)
        model = model.to(self.device)
        
        # 加载检查点
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 设置为评估模式
        model.eval()
        
        logger.info(f"成功加载模型，来自 epoch {checkpoint['epoch']}")
        return model
    
    def _get_class_to_samples(self) -> Dict[int, List[int]]:
        """获取每个类别对应的样本索引"""
        class_to_samples = defaultdict(list)
        
        # 遍历测试集，记录每个类别的样本索引
        for idx, (_, labels) in enumerate(self.test_loader.dataset):
            # 检查labels的类型并相应处理
            if isinstance(labels, torch.Tensor):
                class_id = labels.item()
            else:
                class_id = int(labels)  # 直接转换为整数
            
            class_to_samples[class_id].append(idx)
        
        return dict(class_to_samples)
    
    def extract_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """提取所有图像的特征"""
        logger.info("开始提取特征...")
        
        features_list = []
        labels_list = []
        
        # 在评估模式下提取特征
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="提取特征"):
                images = images.to(self.device, non_blocking=True)
                
                # 使用混合精度
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    embeddings = self.model(images)
                
                # 将特征和标签添加到列表中
                features_list.append(embeddings.cpu().numpy())
                labels_list.append(labels.numpy())
        
        # 合并特征和标签
        features = np.vstack(features_list)
        labels = np.concatenate(labels_list)
        
        logger.info(f"特征提取完成，共 {features.shape[0]} 个样本，特征维度: {features.shape[1]}")
        return features, labels
    
    def build_index(self, features: np.ndarray) -> faiss.Index:
        """使用 faiss 构建特征索引"""
        logger.info("开始构建 faiss 索引...")
        
        # 特征维度
        d = features.shape[1]
        
        # 构建 L2 距离索引
        index = faiss.IndexFlatL2(d)
        
        # 将特征添加到索引中
        index.add(features)
        
        logger.info(f"索引构建完成，包含 {index.ntotal} 个向量")
        return index
    
    def search_index(
        self,
        index: faiss.Index,
        query_features: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """在索引中搜索最相似的 k 个结果"""
        # 搜索 top-k 结果
        distances, indices = index.search(query_features, k)
        
        return distances, indices
    
    def calculate_recall_at_k(
        self,
        query_labels: np.ndarray,
        result_indices: np.ndarray,
        all_labels: np.ndarray,
        k_values: List[int]
    ) -> Dict[int, float]:
        """计算 Recall@K 指标"""
        logger.info("计算 Recall@K 指标...")
        
        # 初始化结果字典
        recall_results = {}
        
        # 对每个 k 值计算 Recall@K
        for k in k_values:
            # 确保 k 不超过结果索引的长度
            if k > result_indices.shape[1]:
                logger.warning(f"k={k} 超过了结果索引的长度 {result_indices.shape[1]}")
                continue
            
            correct = 0
            total = 0
            
            # 遍历每个查询
            for i, query_label in enumerate(query_labels):
                # 获取查询对应的结果
                results = result_indices[i, :k]
                result_labels = all_labels[results]
                
                # 找出与查询相同类别的项目数量
                same_class_count = np.sum(result_labels == query_label)
                
                # 计算该类别应有的相同项目总数（不包括查询本身）
                query_label_int = query_label.item() if isinstance(query_label, torch.Tensor) else int(query_label)
                class_samples = len(self.class_to_samples[query_label_int]) - 1
                
                # 如果没有相同类别的其他样本，跳过
                if class_samples <= 0:
                    continue
                
                # 计算 Recall
                correct += min(same_class_count, class_samples)
                total += class_samples
            
            # 计算平均 Recall@K
            recall_results[k] = correct / total if total > 0 else 0.0
            logger.info(f"Recall@{k}: {recall_results[k]:.4f}")
        
        return recall_results
    
    def evaluate(self, k_values: List[int] = [1, 5, 10, 20, 50]) -> Dict[int, float]:
        """执行完整的评估流程"""
        # 提取特征
        features, labels = self.extract_features()
        
        # 构建索引
        index = self.build_index(features)
        
        # 搜索 (使用所有特征作为查询)
        max_k = max(k_values)
        distances, indices = self.search_index(index, features, max_k + 1)  # +1 因为第一个是查询本身
        
        # 移除第一列（查询本身）
        indices = indices[:, 1:]
        
        # 计算 Recall@K
        recall_results = self.calculate_recall_at_k(
            query_labels=labels,
            result_indices=indices,
            all_labels=labels,
            k_values=k_values
        )
        
        return recall_results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='评估家纺产品图像检索模型')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_epoch33_val22.7788.pth',
                        help='模型检查点路径')
    parser.add_argument('--img_dir', type=str, default='D:/fabriclens-img',
                        help='图像目录路径')
    parser.add_argument('--test_csv', type=str, default='dataset/basic_test_processed.csv',
                        help='测试数据 CSV 文件路径')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--no_amp', action='store_true',
                        help='禁用混合精度计算')
    parser.add_argument('--results_file', type=str, default='evaluation_results.csv',
                        help='评估结果保存的CSV文件路径')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    
    # 创建评估器
    evaluator = Evaluator(
        model_path=args.model_path,
        img_dir=args.img_dir,
        test_csv=args.test_csv,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp
    )
    
    # 执行评估
    k_values = [1, 5, 10, 20, 50]
    recall_results = evaluator.evaluate(k_values=k_values)
    
    # 保存结果到CSV
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'k': list(recall_results.keys()),
        'recall': list(recall_results.values()),
        'model': os.path.basename(args.model_path),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })
    
    # 保存到CSV
    results_df.to_csv(args.results_file, index=False)
    logger.info(f"评估结果已保存到: {args.results_file}")
    
    # 打印结果
    logger.info("评估结果汇总:")
    for k in k_values:
        if k in recall_results:
            logger.info(f"Recall@{k}: {recall_results[k]:.4f}")

if __name__ == '__main__':
    main() 