import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import faiss
import logging
import argparse
import pandas as pd
import time
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from torch.utils.data import DataLoader
from torchvision import models

# 获取项目根目录的绝对路径
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")

# 导入本地模块
from models import HomeTextileNet
from datasets import create_dataloaders
# 基线模型导入
import timm

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BaselineModel(torch.nn.Module):
    def __init__(self, model_name, embedding_dim=512):
        super(BaselineModel, self).__init__()
        self.embedding_dim = embedding_dim

        # 使用预训练的模型
        if model_name == 'resnet50':
            base_model = models.resnet50(pretrained=True)
            self.features = torch.nn.Sequential(*list(base_model.children())[:-1])
            self.fc = torch.nn.Linear(2048, embedding_dim)
        elif model_name == 'efficientnet_b3':
            # 创建不带分类头的EfficientNet模型
            base_model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0)
            self.features = base_model
            # 使用正确的特征维度
            self.fc = torch.nn.Linear(base_model.num_features, embedding_dim)
            logger.info(f"EfficientNet-B3特征维度: {base_model.num_features}")
        else:
            raise ValueError(f"不支持的模型: {model_name}")

        # L2归一化层
        self.l2norm = lambda x: torch.nn.functional.normalize(x, p=2, dim=1)

    def forward(self, x):
        features = self.features(x)
        # 压缩特征
        features = features.view(features.size(0), -1)
        # 投影到嵌入空间
        embeddings = self.fc(features)
        # L2归一化
        embeddings = self.l2norm(embeddings)
        return embeddings

class Evaluator:
    def __init__(
        self,
        model_path: str,
        img_dir: str,
        test_csv: str,
        device: torch.device,
        batch_size: int = 32,
        num_workers: int = 4,
        use_amp: bool = True,
        model_type: str = 'home_textile_net'  # 新增参数：模型类型
    ):
        self.model_path = model_path
        self.img_dir = img_dir
        self.test_csv = test_csv
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_amp = use_amp
        self.model_type = model_type  # 保存模型类型

        # 获取当前工作目录，帮助调试路径问题
        current_dir = os.getcwd()
        logger.info(f"当前工作目录: {current_dir}")

        # 构建数据集文件的绝对路径
        train_csv = os.path.join(DATASET_DIR, "basic_train_processed.csv")
        val_csv = os.path.join(DATASET_DIR, "basic_val_processed.csv")

        # 检查文件是否存在并输出路径信息
        logger.info(f"训练集路径: {train_csv}")
        logger.info(f"验证集路径: {val_csv}")
        logger.info(f"测试集路径: {test_csv}")
        
        if not os.path.exists(train_csv):
            logger.warning(f"找不到训练集文件: {train_csv}")
        
        if not os.path.exists(val_csv):
            logger.warning(f"找不到验证集文件: {val_csv}")
        
        if not os.path.exists(test_csv):
            logger.warning(f"找不到测试集文件: {test_csv}")
            # 尝试构建测试集的绝对路径
            if os.path.basename(test_csv).startswith("basic_test"):
                alt_test_csv = os.path.join(DATASET_DIR, os.path.basename(test_csv))
                if os.path.exists(alt_test_csv):
                    test_csv = alt_test_csv
                    logger.info(f"使用替代测试集路径: {test_csv}")

        # 加载模型
        self.model = self._load_model()

        # 加载数据集
        logger.info(f"加载数据集：train_csv={train_csv}, val_csv={val_csv}, test_csv={test_csv}")
        try:
            _, _, self.test_loader = create_dataloaders(
                train_csv=train_csv,
                val_csv=val_csv,
                test_csv=test_csv,
                img_dir=img_dir,
                batch_size=batch_size,
                num_workers=num_workers
            )
        except Exception as e:
            logger.error(f"加载数据集失败: {str(e)}")
            raise

        # 获取类别信息
        self.class_to_samples = self._get_class_to_samples()

    def _load_model(self) -> torch.nn.Module:
        """加载训练好的模型或基线模型"""
        logger.info(f"加载模型: {self.model_path}, 类型: {self.model_type}")

        if self.model_type == 'home_textile_net':
            # 加载HomeTextileNet模型
            model = HomeTextileNet(embedding_dim=512)
            model = model.to(self.device)

            # 只有在提供了非空模型路径并且文件存在时才加载检查点
            if self.model_path and os.path.exists(self.model_path):
                logger.info(f"加载模型检查点: {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                logger.warning(f"模型文件不存在或未指定: {self.model_path}")
                logger.info("使用未训练的HomeTextileNet模型")

        elif self.model_type == 'home_textile_net_no_mmpsa':
            # 加载不带MMPSA模块的HomeTextileNet
            # 这里我们直接定义HomeTextileNetNoMMPSA类，而不是导入
            class HomeTextileNetNoMMPSA(torch.nn.Module):
                def __init__(self, embedding_dim=512):
                    super(HomeTextileNetNoMMPSA, self).__init__()
                    
                    # 使用ResNet50作为骨干网络
                    self.backbone = models.resnet50(pretrained=True)
                    
                    # 移除原始的全连接层
                    self.backbone = torch.nn.Sequential(*list(self.backbone.children())[:-2])
                    
                    # 全局平均池化替代MMPSA
                    self.global_pool = torch.nn.AdaptiveAvgPool2d(1)
                    
                    # 投影层
                    self.fc = torch.nn.Linear(2048, embedding_dim)
                    
                    # L2归一化
                    self.l2norm = lambda x: torch.nn.functional.normalize(x, p=2, dim=1)
                    
                def forward(self, x):
                    # 特征提取
                    features = self.backbone(x)
                    
                    # 全局池化
                    pooled = self.global_pool(features).view(features.size(0), -1)
                    
                    # 投影到嵌入空间
                    embeddings = self.fc(pooled)
                    
                    # L2归一化
                    embeddings = self.l2norm(embeddings)
                    
                    return embeddings
            
            model = HomeTextileNetNoMMPSA(embedding_dim=512)
            model = model.to(self.device)

            # 只有在提供了非空模型路径并且文件存在时才加载检查点
            if self.model_path and os.path.exists(self.model_path):
                logger.info(f"加载模型检查点: {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                logger.warning(f"模型文件不存在或未指定: {self.model_path}")
                logger.info("使用未训练的HomeTextileNetNoMMPSA模型")

        elif self.model_type == 'resnet50' or self.model_type == 'efficientnet_b3':
            # 加载预训练基线模型
            model = BaselineModel(self.model_type, embedding_dim=512)
            model = model.to(self.device)

            # 只有在提供了非空模型路径并且文件存在时才加载检查点
            if self.model_path and os.path.exists(self.model_path):
                logger.info(f"加载微调后的基线模型检查点: {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                logger.info(f"使用预训练的 {self.model_type} 作为基线模型")

        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        # 设置为评估模式
        model.eval()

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

    def extract_features(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """提取所有图像的特征，并返回平均特征提取时间"""
        logger.info("开始提取特征...")

        features_list = []
        labels_list = []

        total_time = 0.0
        total_images = 0

        # 在评估模式下提取特征
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="提取特征"):
                batch_size = images.size(0)
                total_images += batch_size

                images = images.to(self.device, non_blocking=True)

                # 记录提取特征的开始时间
                start_time = time.time()

                # 使用混合精度
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    embeddings = self.model(images)

                # 记录提取特征的结束时间
                end_time = time.time()

                # 累加处理时间
                batch_time = end_time - start_time
                total_time += batch_time

                # 将特征和标签添加到列表中
                features_list.append(embeddings.cpu().numpy())
                labels_list.append(labels.numpy())

        # 合并特征和标签
        features = np.vstack(features_list)
        labels = np.concatenate(labels_list)

        # 计算平均每张图像的特征提取时间（以毫秒为单位）
        avg_extraction_time = (total_time / total_images) * 1000

        logger.info(f"特征提取完成，共 {features.shape[0]} 个样本，特征维度: {features.shape[1]}")
        logger.info(f"平均每张图像特征提取时间: {avg_extraction_time:.2f} 毫秒")

        return features, labels, avg_extraction_time

    def build_index(self, features: np.ndarray) -> Tuple[faiss.Index, float]:
        """使用 faiss 构建特征索引，并返回构建时间"""
        logger.info("开始构建 faiss 索引...")

        # 特征维度
        d = features.shape[1]

        # 记录开始时间
        start_time = time.time()

        # 构建 L2 距离索引
        index = faiss.IndexFlatL2(d)

        # 将特征添加到索引中
        index.add(features)

        # 记录结束时间
        end_time = time.time()

        # 计算索引构建时间
        index_time = end_time - start_time

        logger.info(f"索引构建完成，包含 {index.ntotal} 个向量，耗时 {index_time:.4f} 秒")
        return index, index_time

    def search_index(
        self,
        index: faiss.Index,
        query_features: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """在索引中搜索最相似的 k 个结果，并返回平均检索时间"""
        logger.info(f"执行检索，查询样本数: {query_features.shape[0]}, k={k}")

        # 记录开始时间
        start_time = time.time()

        # 搜索 top-k 结果
        distances, indices = index.search(query_features, k)

        # 记录结束时间
        end_time = time.time()

        # 计算总检索时间
        total_search_time = end_time - start_time

        # 计算平均每次查询的检索时间（以毫秒为单位）
        avg_search_time = (total_search_time / query_features.shape[0]) * 1000

        logger.info(f"检索完成，平均每次查询耗时: {avg_search_time:.2f} 毫秒")

        return distances, indices, avg_search_time

    def calculate_recall_precision_at_k(
        self,
        query_labels: np.ndarray,
        result_indices: np.ndarray,
        all_labels: np.ndarray,
        k_values: List[int]
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """计算 Recall@K 和 Precision@K 指标"""
        logger.info("计算 Recall@K 和 Precision@K 指标...")

        # 初始化结果字典
        recall_results = {}
        precision_results = {}

        # 对每个 k 值计算 Recall@K 和 Precision@K
        for k in k_values:
            # 确保 k 不超过结果索引的长度
            if k > result_indices.shape[1]:
                logger.warning(f"k={k} 超过了结果索引的长度 {result_indices.shape[1]}")
                continue

            total_recall_correct = 0
            total_recall_samples = 0
            total_precision_correct = 0
            total_precision_queries = 0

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

                # 如果没有相同类别的其他样本，跳过 Recall 计算
                if class_samples <= 0:
                    continue

                # 计算 Recall
                total_recall_correct += min(same_class_count, class_samples)
                total_recall_samples += class_samples

                # 计算 Precision
                total_precision_correct += same_class_count
                total_precision_queries += k

            # 计算平均 Recall@K 和 Precision@K
            recall_results[k] = total_recall_correct / total_recall_samples if total_recall_samples > 0 else 0.0
            precision_results[k] = total_precision_correct / total_precision_queries if total_precision_queries > 0 else 0.0

            logger.info(f"Recall@{k}: {recall_results[k]:.4f}, Precision@{k}: {precision_results[k]:.4f}")

        return recall_results, precision_results

    def evaluate(self, k_values: List[int] = [1, 5, 10, 20, 50]) -> Dict[str, Dict[int, float]]:
        """执行完整的评估流程"""
        # 提取特征
        features, labels, avg_extraction_time = self.extract_features()

        # 构建索引
        index, index_build_time = self.build_index(features)

        # 搜索 (使用所有特征作为查询)
        max_k = max(k_values)
        distances, indices, avg_search_time = self.search_index(index, features, max_k + 1)  # +1 因为第一个是查询本身

        # 移除第一列（查询本身）
        indices = indices[:, 1:]

        # 计算 Recall@K 和 Precision@K
        recall_results, precision_results = self.calculate_recall_precision_at_k(
            query_labels=labels,
            result_indices=indices,
            all_labels=labels,
            k_values=k_values
        )

        # 收集性能结果
        performance_metrics = {
            'avg_extraction_time': avg_extraction_time,  # 毫秒
            'index_build_time': index_build_time,  # 秒
            'avg_search_time': avg_search_time  # 毫秒
        }

        # 返回所有结果
        results = {
            'recall': recall_results,
            'precision': precision_results,
            'performance': performance_metrics
        }

        return results

def main():
    # 获取项目根目录的绝对路径
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='评估家纺产品图像检索模型')
    parser.add_argument('--model_path', type=str, default='',
                        help='模型检查点路径')
    parser.add_argument('--img_dir', type=str, default='D:/fabriclens-img',
                        help='图像目录路径')
    parser.add_argument('--test_csv', type=str, default=os.path.join(project_root, 'dataset', 'basic_test_processed.csv'),
                        help='测试数据 CSV 文件路径')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--no_amp', action='store_true',
                        help='禁用混合精度计算')
    parser.add_argument('--results_file', type=str, default='evaluation_results.csv',
                        help='评估结果保存的CSV文件路径')
    parser.add_argument('--model_type', type=str, default='home_textile_net',
                        choices=['home_textile_net', 'home_textile_net_no_mmpsa', 'resnet50', 'efficientnet_b3'],
                        help='要评估的模型类型')

    args = parser.parse_args()

    # 显示工作目录和参数
    logger.info(f"当前工作目录: {os.getcwd()}")
    logger.info(f"项目根目录: {project_root}")
    logger.info(f"参数: model_path={args.model_path}, img_dir={args.img_dir}, test_csv={args.test_csv}")

    # 检查文件存在性
    if not os.path.exists(args.test_csv):
        logger.warning(f"测试CSV文件不存在: {args.test_csv}")
    if not os.path.exists(args.img_dir):
        logger.warning(f"图像目录不存在: {args.img_dir}")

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
        use_amp=not args.no_amp,
        model_type=args.model_type
    )

    # 执行评估
    k_values = [1, 5, 10, 20, 50]
    results = evaluator.evaluate(k_values=k_values)

    # 创建结果文件的绝对路径
    results_path = os.path.abspath(args.results_file)
    
    # 保存结果到CSV
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'k': list(results['recall'].keys()),
        'recall': list(results['recall'].values()),
        'precision': list(results['precision'].values()),
        'model': f"{args.model_type}" + (f"_{os.path.basename(args.model_path)}" if args.model_path else "_pretrained"),
        'avg_extraction_time_ms': results['performance']['avg_extraction_time'],
        'avg_search_time_ms': results['performance']['avg_search_time'],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

    # 保存到CSV
    results_df.to_csv(results_path, index=False)
    logger.info(f"评估结果已保存到: {results_path}")

    # 打印结果
    logger.info("评估结果汇总:")
    precision_results = results['precision']
    for k in k_values:
        if k in results['recall']:
            logger.info(f"Recall@{k}: {results['recall'][k]:.4f}, Precision@{k}: {precision_results[k]:.4f}")

    logger.info(f"平均特征提取时间: {results['performance']['avg_extraction_time']:.2f} 毫秒/图像")
    logger.info(f"平均检索响应时间: {results['performance']['avg_search_time']:.2f} 毫秒/查询")

if __name__ == '__main__':
    main()