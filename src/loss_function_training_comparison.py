import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
import time
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import faiss
from datetime import datetime
from typing import Dict, List, Tuple
import gc

from models import HomeTextileNet
from losses import ArcFaceLoss, PDArcFaceLoss, StablePDArcFaceLoss
from datasets import create_dataloaders

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 获取项目根目录的绝对路径
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOSS_COMPARISON_DIR = os.path.join(PROJECT_ROOT, "loss_comparison_results")

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class LossFunctionTrainer:
    def __init__(
        self,
        loss_functions: Dict[str, nn.Module],
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        save_dir: str,
        epochs: int = 30,
        lr: float = 5e-4,
        batch_size: int = 8,
        embedding_dim: int = 512,
    ):
        self.loss_functions = loss_functions
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.save_dir = save_dir
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存每个损失函数的训练结果
        self.training_histories = {}
        self.evaluation_results = {}
        
        logger.info(f"将使用 {len(loss_functions)} 个损失函数训练模型: {list(loss_functions.keys())}")
    
    def train_all_loss_functions(self):
        """训练每个损失函数的模型"""
        for loss_name, loss_fn in self.loss_functions.items():
            logger.info(f"开始训练 {loss_name} 模型...")
            
            # 创建模型
            model = HomeTextileNet(embedding_dim=self.embedding_dim, dropout_rate=0.2)
            model = model.to(self.device)
            
            # 创建优化器 - 针对PDArcFaceLoss使用更保守的学习率
            if loss_name == 'PDArcFaceLoss':
                optimizer = optim.AdamW(
                    model.parameters(),
                    lr=self.lr * 0.5,  # 降低学习率以提高稳定性
                    weight_decay=0.01,
                    eps=1e-8
                )
            else:
                optimizer = optim.AdamW(
                    model.parameters(),
                    lr=self.lr,
                    weight_decay=0.01,
                    eps=1e-8
                )
            
            # 训练模型
            history = self.train_model(model, loss_fn, optimizer, loss_name)
            self.training_histories[loss_name] = history
            
            # 评估模型
            results = self.evaluate_model(model, loss_name)
            self.evaluation_results[loss_name] = results
        
        # 比较所有损失函数
        self.compare_loss_functions()
        
        logger.info("所有损失函数训练和评估完成")
    
    def train_model(self, model: nn.Module, loss_fn: nn.Module, optimizer: optim.Optimizer, loss_name: str):
        """训练单个模型"""
        # 创建进度条
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_recall': {k: [] for k in [1, 5, 10, 20]},
            'epoch_time': []
        }
        
        # 创建学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # 最佳模型检查点
        best_val_loss = float('inf')
        best_epoch = -1
        
        # 主训练循环
        for epoch in range(self.epochs):
            logger.info(f"Epoch {epoch+1}/{self.epochs} - 训练 {loss_name} 模型")
            
            # 记录开始时间
            start_time = time.time()
            
            # 训练一个epoch
            train_loss = self._train_epoch(model, loss_fn, optimizer, loss_name)
            
            # 验证
            val_loss, recall_at_k = self._validate(model, loss_fn)
            
            # 记录时间
            epoch_time = time.time() - start_time
            
            # 更新学习率
            scheduler.step(val_loss)
            
            # 保存历史记录
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            for k, recall in recall_at_k.items():
                history['val_recall'][k].append(recall)
            history['epoch_time'].append(epoch_time)
            
            # 记录日志
            log_str = f"Epoch {epoch+1}/{self.epochs} - 损失函数: {loss_name} - " \
                      f"训练损失: {train_loss:.4f} - " \
                      f"验证损失: {val_loss:.4f} - " \
                      f"耗时: {epoch_time:.2f}秒"
            
            # 添加Recall@K到日志
            for k, recall in recall_at_k.items():
                log_str += f" - Recall@{k}: {recall:.4f}"
            
            logger.info(log_str)
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                # 保存模型 - 使用与ArcFaceLoss一致的路径
                model_save_dir = os.path.join(self.save_dir, "loss_comparison")
                os.makedirs(model_save_dir, exist_ok=True)
                checkpoint_path = os.path.join(model_save_dir, f"{loss_name}_best.pth")
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss
                }, checkpoint_path)
                logger.info(f"保存最佳模型: {checkpoint_path}")
        
        # 保存训练历史
        history_df = pd.DataFrame({
            'epoch': list(range(1, self.epochs + 1)),
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            **{f'recall@{k}': history['val_recall'][k] for k in history['val_recall']},
            'epoch_time': history['epoch_time']
        })
        
        # 使用与模型相同的保存目录
        model_save_dir = os.path.join(self.save_dir, "loss_comparison")
        os.makedirs(model_save_dir, exist_ok=True)
        history_path = os.path.join(model_save_dir, f"{loss_name}_history.csv")
        history_df.to_csv(history_path, index=False)
        
        logger.info(f"{loss_name} 模型训练完成 - 最佳验证损失: {best_val_loss:.4f} 在 epoch {best_epoch+1}")
        
        # 加载最佳模型
        model_save_dir = os.path.join(self.save_dir, "loss_comparison")
        checkpoint_path = os.path.join(model_save_dir, f"{loss_name}_best.pth")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return history
    
    def _train_epoch(self, model: nn.Module, loss_fn: nn.Module, optimizer: optim.Optimizer, loss_name: str):
        """训练一个epoch"""
        model.train()
        total_loss = 0.0
        batch_count = 0
        skipped_batches = 0
        
        # 创建进度条
        progress_bar = tqdm(self.train_loader, desc=f"训练 {loss_name}")
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            try:
                # 检查数据是否有效
                if torch.isnan(images).any() or torch.isinf(images).any():
                    skipped_batches += 1
                    continue
                
                # 将数据移至设备
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 清除梯度
                optimizer.zero_grad()
                
                # 前向传播
                embeddings = model(images)
                
                # 计算损失
                loss = loss_fn(embeddings, labels)
                
                # 处理特殊情况：如果是PDArcFaceLoss且损失过大，跳过这个批次
                if loss_name == 'PDArcFaceLoss' and (torch.isnan(loss) or torch.isinf(loss) or loss > 100):
                    skipped_batches += 1
                    continue
                
                # 反向传播
                loss.backward()
                
                # 对PDArcFaceLoss应用梯度裁剪
                if loss_name == 'PDArcFaceLoss':
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                
                # 更新参数
                optimizer.step()
                
                # 累加损失
                total_loss += loss.item()
                batch_count += 1
                
                # 更新进度条
                progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
                
            except Exception as e:
                logger.warning(f"训练批次 {batch_idx} 出错: {str(e)}")
                skipped_batches += 1
                continue
        
        # 报告跳过的批次
        if skipped_batches > 0:
            logger.info(f"{loss_name} 训练中跳过了 {skipped_batches}/{len(self.train_loader)} 个批次")
        
        # 计算平均损失
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        return avg_loss
    
    def _validate(self, model: nn.Module, loss_fn: nn.Module):
        """验证模型,计算验证损失和Recall@K"""
        model.eval()
        total_loss = 0.0
        batch_count = 0
        
        # 收集所有特征和标签
        all_embeddings = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="验证"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                embeddings = model(images)
                
                # 计算损失
                loss = loss_fn(embeddings, labels)
                total_loss += loss.item()
                batch_count += 1
                
                # 收集特征和标签
                all_embeddings.append(embeddings.cpu())
                all_labels.append(labels.cpu())
        
        # 计算平均验证损失
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        # 计算Recall@K
        embeddings_tensor = torch.cat(all_embeddings, dim=0)
        labels_tensor = torch.cat(all_labels, dim=0)
        recall_at_k = self._calculate_recall_at_k(embeddings_tensor, labels_tensor)
        
        return avg_loss, recall_at_k
    
    def _calculate_recall_at_k(self, embeddings: torch.Tensor, labels: torch.Tensor, k_values: List[int] = [1, 5, 10, 20]):
        """计算Recall@K指标"""
        # 将特征转换为numpy数组
        embeddings_np = embeddings.numpy()
        labels_np = labels.numpy()
        
        # 标准化特征
        faiss.normalize_L2(embeddings_np)
        
        # 创建索引
        index = faiss.IndexFlatIP(embeddings_np.shape[1])  # 内积（余弦相似度）
        index.add(embeddings_np)
        
        # 搜索
        max_k = max(k_values)
        _, indices = index.search(embeddings_np, max_k + 1)  # +1因为第一个结果是查询本身
        
        # 计算Recall@K
        recall_dict = {}
        for k in k_values:
            if k >= indices.shape[1]:
                continue
                
            # 去掉第一列（查询本身）
            nn_indices = indices[:, 1:k+1]
            
            # 获取每个查询的K个近邻的标签
            nn_labels = np.take(labels_np, nn_indices)
            
            # 计算有多少查询结果包含同类别的样本
            correct = 0
            total = 0
            
            # 按类别分组，计算Recall
            unique_labels = np.unique(labels_np)
            for label in unique_labels:
                # 获取该类别的查询索引
                query_indices = np.where(labels_np == label)[0]
                if len(query_indices) <= 1:
                    continue  # 跳过只有一个样本的类别
                
                # 对于每个查询
                for idx in query_indices:
                    # 获取近邻标签
                    nn_label_row = nn_labels[idx]
                    # 计算有多少近邻与查询同类
                    correct_nn = np.sum(nn_label_row == label)
                    # 该类别的总样本数量-1（排除查询本身）
                    total_possible = len(query_indices) - 1
                    # 累加正确的近邻数量
                    correct += min(correct_nn, total_possible)
                    # 累加可能的正确数量
                    total += total_possible
            
            # 计算平均Recall@K
            recall_dict[k] = correct / total if total > 0 else 0.0
            
        return recall_dict
    
    def evaluate_model(self, model: nn.Module, loss_name: str):
        """在测试集上评估模型"""
        logger.info(f"在测试集上评估 {loss_name} 模型...")
        
        model.eval()
        
        # 收集所有特征和标签
        all_embeddings = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc=f"评估 {loss_name}"):
                images = images.to(self.device)
                
                # 前向传播
                embeddings = model(images)
                
                # 收集特征和标签
                all_embeddings.append(embeddings.cpu())
                all_labels.append(labels.cpu())
        
        # 连接特征和标签
        embeddings_tensor = torch.cat(all_embeddings, dim=0)
        labels_tensor = torch.cat(all_labels, dim=0)
        
        # 计算指标
        recall_at_k = self._calculate_recall_at_k(embeddings_tensor, labels_tensor)
        precision_at_k = self._calculate_precision_at_k(embeddings_tensor, labels_tensor)
        
        # 构建结果字典
        results = {
            'recall': recall_at_k,
            'precision': precision_at_k
        }
        
        # 打印结果
        logger.info(f"{loss_name} 模型评估结果:")
        for k, recall in recall_at_k.items():
            logger.info(f"Recall@{k}: {recall:.4f}")
        for k, precision in precision_at_k.items():
            logger.info(f"Precision@{k}: {precision:.4f}")
        
        return results
    
    def _calculate_precision_at_k(self, embeddings: torch.Tensor, labels: torch.Tensor, k_values: List[int] = [1, 5, 10, 20]):
        """计算Precision@K指标"""
        # 将特征转换为numpy数组
        embeddings_np = embeddings.numpy()
        labels_np = labels.numpy()
        
        # 标准化特征
        faiss.normalize_L2(embeddings_np)
        
        # 创建索引
        index = faiss.IndexFlatIP(embeddings_np.shape[1])  # 内积（余弦相似度）
        index.add(embeddings_np)
        
        # 搜索
        max_k = max(k_values)
        _, indices = index.search(embeddings_np, max_k + 1)  # +1因为第一个结果是查询本身
        
        # 计算Precision@K
        precision_dict = {}
        for k in k_values:
            if k >= indices.shape[1]:
                continue
                
            # 去掉第一列（查询本身）
            nn_indices = indices[:, 1:k+1]
            
            # 获取每个查询的K个近邻的标签
            nn_labels = np.take(labels_np, nn_indices)
            
            # 计算总体精确率
            total_correct = 0
            total_retrieved = 0
            
            # 遍历每个查询
            for i, query_label in enumerate(labels_np):
                # 计算该查询的正确检索数
                correct_retrievals = np.sum(nn_labels[i] == query_label)
                total_correct += correct_retrievals
                total_retrieved += k
            
            # 计算平均Precision@K
            precision_dict[k] = total_correct / total_retrieved if total_retrieved > 0 else 0.0
            
        return precision_dict
    
    def compare_loss_functions(self):
        """比较所有损失函数的性能"""
        logger.info("比较所有损失函数的性能...")
        
        # 1. 创建训练历史对比图
        self._plot_training_history()
        
        # 2. 创建测试集评估结果对比图
        self._plot_evaluation_results()
        
        # 3. 创建性能对比表
        self._create_comparison_table()
    
    def _plot_training_history(self):
        """绘制训练历史对比图"""
        loss_names = list(self.training_histories.keys())
        
        # 设置图表样式
        plt.style.use('ggplot')
        
        # 使用与模型相同的保存目录
        save_dir = os.path.join(self.save_dir, "loss_comparison")
        os.makedirs(save_dir, exist_ok=True)
        
        # 绘制训练损失对比图
        plt.figure(figsize=(10, 6))
        for loss_name in loss_names:
            history = self.training_histories[loss_name]
            plt.plot(range(1, len(history['train_loss']) + 1), history['train_loss'], label=f"{loss_name}")
        
        plt.xlabel('训练周期')
        plt.ylabel('训练损失')
        plt.title('不同损失函数的训练损失对比')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'train_loss_comparison.png'), dpi=300)
        plt.close()
        
        # 绘制验证损失对比图
        plt.figure(figsize=(10, 6))
        for loss_name in loss_names:
            history = self.training_histories[loss_name]
            plt.plot(range(1, len(history['val_loss']) + 1), history['val_loss'], label=f"{loss_name}")
        
        plt.xlabel('训练周期')
        plt.ylabel('验证损失')
        plt.title('不同损失函数的验证损失对比')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'val_loss_comparison.png'), dpi=300)
        plt.close()
        
        # 绘制Recall@K对比图
        for k in [1, 5, 10, 20]:
            plt.figure(figsize=(10, 6))
            for loss_name in loss_names:
                history = self.training_histories[loss_name]
                plt.plot(range(1, len(history['val_recall'][k]) + 1), history['val_recall'][k], label=f"{loss_name}")
            
            plt.xlabel('训练周期')
            plt.ylabel(f'Recall@{k}')
            plt.title(f'不同损失函数的验证集Recall@{k}对比')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, f'val_recall_{k}_comparison.png'), dpi=300)
            plt.close()
    
    def _plot_evaluation_results(self):
        """绘制测试集评估结果对比图"""
        loss_names = list(self.evaluation_results.keys())
        
        # 获取所有K值
        k_values = self.evaluation_results[loss_names[0]]['recall'].keys()
        
        # 设置图表样式
        plt.style.use('ggplot')
        
        # 使用与模型相同的保存目录
        save_dir = os.path.join(self.save_dir, "loss_comparison")
        os.makedirs(save_dir, exist_ok=True)
        
        # 绘制Recall@K对比图
        plt.figure(figsize=(10, 6))
        for loss_name in loss_names:
            results = self.evaluation_results[loss_name]
            recall_values = [results['recall'][k] for k in k_values]
            plt.plot(list(k_values), recall_values, marker='o', label=loss_name)
        
        plt.xlabel('K值')
        plt.ylabel('Recall@K')
        plt.title('不同损失函数的测试集Recall@K对比')
        plt.legend()
        plt.grid(True)
        plt.xticks(list(k_values))
        plt.savefig(os.path.join(save_dir, 'test_recall_comparison.png'), dpi=300)
        plt.close()
        
        # 绘制Precision@K对比图
        plt.figure(figsize=(10, 6))
        for loss_name in loss_names:
            results = self.evaluation_results[loss_name]
            precision_values = [results['precision'][k] for k in k_values]
            plt.plot(list(k_values), precision_values, marker='o', label=loss_name)
        
        plt.xlabel('K值')
        plt.ylabel('Precision@K')
        plt.title('不同损失函数的测试集Precision@K对比')
        plt.legend()
        plt.grid(True)
        plt.xticks(list(k_values))
        plt.savefig(os.path.join(save_dir, 'test_precision_comparison.png'), dpi=300)
        plt.close()
    
    def _create_comparison_table(self):
        """创建性能对比表"""
        loss_names = list(self.evaluation_results.keys())
        
        # 准备表格数据
        table_data = {}
        
        # 添加Recall@K列
        for k in self.evaluation_results[loss_names[0]]['recall'].keys():
            recall_values = [self.evaluation_results[loss_name]['recall'][k] for loss_name in loss_names]
            table_data[f'Recall@{k}'] = recall_values
        
        # 添加Precision@K列
        for k in self.evaluation_results[loss_names[0]]['precision'].keys():
            precision_values = [self.evaluation_results[loss_name]['precision'][k] for loss_name in loss_names]
            table_data[f'Precision@{k}'] = precision_values
        
        # 创建DataFrame
        df = pd.DataFrame(table_data, index=loss_names)
        
        # 使用与模型相同的保存目录
        model_save_dir = os.path.join(self.save_dir, "loss_comparison")
        os.makedirs(model_save_dir, exist_ok=True)
        
        # 保存到CSV
        csv_path = os.path.join(model_save_dir, 'loss_function_comparison.csv')
        df.to_csv(csv_path)
        
        # 同时创建HTML版本，方便查看
        html_path = os.path.join(model_save_dir, 'loss_function_comparison.html')
        df.to_html(html_path)
        
        logger.info(f"性能对比表已保存到: {csv_path}")
        
        # 打印表格
        print("\n损失函数性能对比表:")
        print(df.to_string())

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练和评估不同损失函数的模型')
    parser.add_argument('--img_dir', type=str, default='D:/fabriclens-img',
                        help='图像目录路径')
    parser.add_argument('--epochs', type=int, default=10,
                        help='每个损失函数的训练周期数')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='学习率')
    parser.add_argument('--save_dir', type=str, default=LOSS_COMPARISON_DIR,
                        help='结果保存目录')
    parser.add_argument('--loss_functions', type=str, nargs='+',
                        default=['ArcFaceLoss', 'PDArcFaceLoss', 'StablePDArcFaceLoss'],
                        help='要比较的损失函数')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    
    # 确保与ArcFaceLoss相同的保存路径结构
    save_dir = os.path.join(PROJECT_ROOT, "loss_comparison_results")
    os.makedirs(save_dir, exist_ok=True)
    
    # 使用绝对路径
    train_csv = os.path.join(DATASET_DIR, 'basic_train_processed.csv')
    val_csv = os.path.join(DATASET_DIR, 'basic_val_processed.csv')
    test_csv = os.path.join(DATASET_DIR, 'basic_test_processed.csv')
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        img_dir=args.img_dir,
        batch_size=args.batch_size,
        num_workers=2
    )
    
    # 获取类别总数
    num_classes = len(train_loader.dataset.spu_to_class)
    
    # 创建损失函数字典
    loss_functions = {}
    
    if 'ArcFaceLoss' in args.loss_functions:
        loss_functions['ArcFaceLoss'] = ArcFaceLoss(
            embedding_dim=512,
            num_classes=num_classes,
            m=0.5,
            s=30.0
        )
    
    if 'PDArcFaceLoss' in args.loss_functions:
        loss_functions['PDArcFaceLoss'] = PDArcFaceLoss(
            embedding_dim=512,
            num_classes=num_classes,
            m=0.2,      # 已在PDArcFaceLoss类中修改为0.2
            k=0.975,    # 已在PDArcFaceLoss类中修改为0.975
            s=15.0,     # 已在PDArcFaceLoss类中修改为15.0
            t=1.2       # 增加温度参数，降低梯度强度
        )
    
    if 'StablePDArcFaceLoss' in args.loss_functions:
        loss_functions['StablePDArcFaceLoss'] = StablePDArcFaceLoss(
            embedding_dim=512,
            num_classes=num_classes,
            m=0.2,
            s=15.0,
            eps=1e-7,
            grad_clip=0.1
        )
    
    # 将损失函数移至设备
    for name, loss_fn in loss_functions.items():
        loss_functions[name] = loss_fn.to(device)
    
    # 创建训练器
    trainer = LossFunctionTrainer(
        loss_functions=loss_functions,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_dir=save_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size
    )
    
    # 训练并评估所有损失函数
    trainer.train_all_loss_functions()

if __name__ == '__main__':
    main() 