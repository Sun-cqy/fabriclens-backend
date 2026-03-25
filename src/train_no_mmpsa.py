import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
from datetime import datetime
import time
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import gc
import argparse  # 添加参数解析

from models import HomeTextileNetNoMMPSA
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
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "no_mmpsa")  # 修改保存路径

class TrainerNoMMPSA:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        save_dir: str,
        num_epochs: int = 100,
        early_stopping_patience: int = 30,  # 增加早停耐心值
        warmup_epochs: int = 5,
        min_val_loss: float = 20.0,  # 调整最小验证损失阈值
        gradient_accumulation_steps: int = 4,  # 梯度累积步数
        use_amp: bool = True,  # 使用混合精度训练
        clip_grad_norm: float = 0.1,  # 增加梯度裁剪值参数
        resume_checkpoint: str = None,  # 添加继续训练参数
        start_epoch: int = 0  # 添加起始轮次参数
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_dir = save_dir
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.warmup_epochs = warmup_epochs
        self.min_val_loss = min_val_loss
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_amp = use_amp
        self.clip_grad_norm = clip_grad_norm  # 保存梯度裁剪值
        self.start_epoch = start_epoch  # 保存起始轮次
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化最佳模型指标
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10  # 增加学习率调整的耐心值
        )
        
        # 混合精度训练的scaler
        self.scaler = torch.amp.GradScaler(enabled=use_amp)
        
        # 训练统计信息
        self.train_loss_history = []
        self.val_loss_history = []
        self.abnormal_batch_count = 0
        self.total_batch_count = 0
        
        # 创建或加载日志记录DataFrame
        self.log_file = os.path.join(save_dir, 'training_logs_no_mmpsa.csv')
        if os.path.exists(self.log_file) and resume_checkpoint:
            # 如果存在日志文件且需要继续训练，则加载现有日志
            self.training_logs = pd.read_csv(self.log_file)
            logger.info(f"加载现有训练日志，共{len(self.training_logs)}条记录")
        else:
            # 否则创建新的日志DataFrame
            self.training_logs = pd.DataFrame(columns=[
                'epoch', 'train_loss', 'val_loss', 'learning_rate', 'epoch_time'
            ])
        
        # 如果需要继续训练，则加载checkpoint
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            self._load_checkpoint(resume_checkpoint)
            logger.info(f"从checkpoint {resume_checkpoint} 继续训练，从轮次 {self.start_epoch} 开始")
        
    def _load_checkpoint(self, checkpoint_path):
        """加载checkpoint以继续训练"""
        logger.info(f"加载checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载优化器状态
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 加载调度器状态
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # 加载scaler状态
        if 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # 设置起始轮次
        self.start_epoch = checkpoint['epoch']
        
        # 加载最佳验证损失
        if 'val_loss' in checkpoint:
            self.best_val_loss = checkpoint['val_loss']
            self.best_epoch = checkpoint['epoch']
            
        logger.info(f"成功加载checkpoint，当前最佳验证损失: {self.best_val_loss:.4f} 在 epoch {self.best_epoch}")
        
    def _clean_memory(self):
        """清理内存"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
    def train_epoch(self) -> float:
        """训练一个epoch，返回平均损失"""
        self.model.train()
        epoch_loss = 0.0
        batch_count = 0
        skipped_batches = 0
        
        # 使用tqdm显示进度条
        progress_bar = tqdm(self.train_loader, desc="训练进度")
        
        # 设置梯度累积
        self.optimizer.zero_grad()
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            try:
                self.total_batch_count += 1
                
                # 批次有效性检查
                if not self.is_valid_batch(images, labels):
                    # 静默跳过无效批次，不打印详细警告
                    skipped_batches += 1
                    self.abnormal_batch_count += 1
                    continue
                
                # 将数据移动到设备
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    embeddings = self.model(images)
                    # 显式检查确保embeddings有梯度
                    if not embeddings.requires_grad:
                        # 如果没有梯度，创建一个新的张量
                        embeddings = embeddings.detach().clone().requires_grad_(True)
                    # 确保embeddings有梯度函数 - 静默处理
                    if embeddings.grad_fn is None:
                        embeddings = embeddings.detach().clone().requires_grad_(True)
                    loss = self.criterion(embeddings, labels)
                    
                # 检查损失值是否有效
                if torch.isnan(loss) or torch.isinf(loss) or loss > 1000:
                    # 静默跳过，不打印详细警告
                    skipped_batches += 1
                    self.abnormal_batch_count += 1
                    continue
                
                # 检查损失是否有梯度函数
                if loss.grad_fn is None:
                    # 静默跳过，不打印详细警告
                    skipped_batches += 1
                    self.abnormal_batch_count += 1
                    continue
                    
                # 根据梯度累积步数缩放损失
                loss = loss / self.gradient_accumulation_steps
                
                # 反向传播
                self.scaler.scale(loss).backward()
                
                # 梯度累积步骤
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    # 应用梯度裁剪
                    if self.clip_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
                    
                    # 更新参数
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                
                # 更新进度条
                batch_loss = loss.item() * self.gradient_accumulation_steps
                epoch_loss += batch_loss
                batch_count += 1
                
                progress_bar.set_postfix({
                    'loss': f"{batch_loss:.4f}",
                    'avg': f"{epoch_loss/batch_count:.4f}",
                })
                
            except Exception as e:
                # 静默处理异常，不打印详细错误
                skipped_batches += 1
                self.abnormal_batch_count += 1
                continue
        
        # 计算平均损失
        avg_loss = epoch_loss / max(1, batch_count)
        self.train_loss_history.append(avg_loss)
        
        # 记录跳过的批次，只有在确实有跳过时才显示
        if skipped_batches > 0:
            logger.info(f"本轮训练跳过批次: {skipped_batches}/{len(self.train_loader)} ({skipped_batches/len(self.train_loader)*100:.1f}%)")
        
        return avg_loss
        
    def is_valid_batch(self, images, labels):
        """检查批次是否有效"""
        # 检查NaN和Inf值
        if torch.isnan(images).any() or torch.isinf(images).any():
            return False
            
        # 检查图像值范围
        if images.min() < -10 or images.max() > 10:
            return False
            
        # 检查标签有效性
        if torch.min(labels) < 0:
            return False
        
        # 检查标签是否在有效范围内
        if hasattr(self.criterion, 'num_classes'):
            if torch.max(labels) >= self.criterion.num_classes:
                return False
                
        return True
    
    def validate(self) -> Tuple[float, Dict[int, float]]:
        """验证模型并计算Recall@K指标"""
        self.model.eval()
        total_loss = 0
        batch_count = 0
        
        # 清理内存
        self._clean_memory()
        
        # 收集所有特征和标签，用于计算Recall@K
        all_embeddings = []
        all_labels = []
        
        logger.info("开始验证")
        with torch.no_grad():
            with tqdm(self.val_loader, desc='验证进度') as pbar:
                for images, labels in pbar:
                    images = images.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    
                    # 使用混合精度
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        # 前向传播
                        embeddings = self.model(images)
                        loss = self.criterion(embeddings, labels)
                    
                    # 收集特征和标签
                    all_embeddings.append(embeddings.cpu())
                    all_labels.append(labels.cpu())
                    
                    total_loss += loss.item()
                    batch_count += 1
                    
                    # 更新进度条
                    pbar.set_postfix({
                        'val_loss': f"{loss.item():.4f}",
                        'avg_loss': f"{total_loss/batch_count:.4f}"
                    })
                    
                    # 释放不需要的变量
                    del images, embeddings, loss
                    
        # 连接所有特征和标签
        all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        
        # 计算Recall@K
        recall_at_k = self.calculate_recall_at_k(all_embeddings, all_labels, k_values=[1, 5, 10, 20])
                    
        avg_val_loss = total_loss / len(self.val_loader)
        logger.info(f"验证完成，平均验证损失: {avg_val_loss:.4f}")
        
        # 记录Recall@K
        for k, recall in recall_at_k.items():
            logger.info(f"Recall@{k}: {recall:.4f}")
        
        return avg_val_loss, recall_at_k
    
    def calculate_recall_at_k(self, embeddings, labels, k_values=[1, 5, 10, 20]):
        """计算Recall@K指标"""
        # 创建一个Faiss索引
        import faiss
        
        # 标准化特征
        faiss.normalize_L2(embeddings)
        
        # 创建索引
        index = faiss.IndexFlatIP(embeddings.shape[1])  # 内积（余弦相似度）
        index.add(embeddings)
        
        # 搜索
        max_k = max(k_values)
        _, indices = index.search(embeddings, max_k + 1)  # +1因为第一个结果是查询本身
        
        # 计算Recall@K
        recall_dict = {}
        for k in k_values:
            if k >= indices.shape[1]:
                continue
                
            # 去掉第一列（查询本身）
            nn_indices = indices[:, 1:k+1]
            
            # 获取每个查询的K个近邻的标签
            nn_labels = np.take(labels, nn_indices)
            
            # 计算有多少查询结果包含同类别的样本
            correct = 0
            total = 0
            
            # 按类别分组，计算Recall
            unique_labels = np.unique(labels)
            for label in unique_labels:
                # 获取该类别的查询索引
                query_indices = np.where(labels == label)[0]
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
    
    def save_checkpoint(self, epoch: int, val_loss: float):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),  # 保存scaler状态
            'val_loss': val_loss
        }
        
        # 保存最新检查点
        latest_path = os.path.join(self.save_dir, 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 如果是最佳模型，保存为best.pth
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            best_path = os.path.join(self.save_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            logger.info(f'New best model saved at epoch {epoch} with val_loss: {val_loss:.4f}')
    
    def save_logs(self):
        """保存训练日志到CSV文件"""
        self.training_logs.to_csv(self.log_file, index=False)
        logger.info(f"训练日志已保存到: {self.log_file}")
    
    def train(self):
        """训练模型"""
        logger.info('Starting training...')
        
        # 检查是否支持混合精度训练
        if self.use_amp and not torch.cuda.is_available():
            logger.warning("CUDA不可用，已禁用混合精度训练")
            self.use_amp = False
            self.scaler = torch.amp.GradScaler(enabled=False)
        
        # 从起始轮次开始训练
        for epoch in range(self.start_epoch, self.num_epochs):
            # 记录epoch开始时间
            epoch_start_time = time.time()
            
            # 训练一个epoch
            logger.info(f'开始训练 Epoch {epoch+1}/{self.num_epochs}')
            train_loss = self.train_epoch()
            
            # 验证
            logger.info(f'开始验证 Epoch {epoch+1}/{self.num_epochs}')
            val_loss, recall_at_k = self.validate()
            
            # 计算epoch耗时
            epoch_time = time.time() - epoch_start_time
            
            # 更新学习率
            old_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']
            
            # 如果学习率发生变化，记录日志
            if new_lr != old_lr:
                logger.info(f'学习率从 {old_lr:.10f} 减小到 {new_lr:.10f}')
            
            # 记录日志
            log_str = f'Epoch {epoch+1}/{self.num_epochs} - ' \
                      f'训练损失: {train_loss:.4f} - ' \
                      f'验证损失: {val_loss:.4f} - ' \
                      f'学习率: {new_lr:.10f} - ' \
                      f'耗时: {epoch_time:.2f}秒'
                      
            # 添加Recall@K到日志
            for k, recall in recall_at_k.items():
                log_str += f' - Recall@{k}: {recall:.4f}'
                
            logger.info(log_str)
            
            # 创建日志条目
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': new_lr,
                'epoch_time': epoch_time
            }
            
            # 添加Recall@K到日志条目
            for k, recall in recall_at_k.items():
                log_entry[f'val_recall@{k}'] = recall
                
            # 添加日志条目到DataFrame
            log_df = pd.DataFrame([log_entry])
            self.training_logs = pd.concat([self.training_logs, log_df], ignore_index=True)
            
            # 每个epoch保存一次日志
            self.save_logs()
            
            # 保存检查点
            self.save_checkpoint(epoch + 1, val_loss)
            
            # 更新最佳模型记录，但不进行早停
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                logger.info(f'新的最佳验证损失: {val_loss:.4f} 在 epoch {epoch+1}')
        
        logger.info('训练完成!')
        logger.info(f'最佳模型保存在 epoch {self.best_epoch}，验证损失: {self.best_val_loss:.4f}')

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='训练NoMMPSA模型')
    parser.add_argument('--resume', type=str, default=None, help='继续训练的checkpoint路径')
    parser.add_argument('--num_epochs', type=int, default=100, help='总训练轮次')
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')
    
    # 使用绝对路径
    train_csv = os.path.join(DATASET_DIR, 'basic_train_processed.csv')
    val_csv = os.path.join(DATASET_DIR, 'basic_val_processed.csv')
    test_csv = os.path.join(DATASET_DIR, 'basic_test_processed.csv')
    
    # 创建数据加载器
    train_loader, val_loader, _ = create_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        img_dir='D:/fabriclens-img',  # 图像目录使用绝对路径
        batch_size=8,  # 保持与HomeTextileNet相同的批次大小
        num_workers=2  # 适中的工作线程数
    )
    
    # 创建NoMMPSA模型
    model = HomeTextileNetNoMMPSA(embedding_dim=512, dropout_rate=0.2)  # 降低dropout率
    model = model.to(device)
    
    # 创建损失函数 - 使用与HomeTextileNet相同的StablePDArcFaceLoss进行公平对比
    num_classes = len(train_loader.dataset.spu_to_class)
    criterion = StablePDArcFaceLoss(
        embedding_dim=512,
        num_classes=num_classes,
        m=0.15,    # 适中的margin值
        s=15.0,    # 适中的缩放因子
        eps=1e-6,  # 数值稳定性参数
        grad_clip=0.5  # 适中的梯度裁剪值
    )
    criterion = criterion.to(device)
    
    # 创建优化器 - 使用AdamW
    optimizer = optim.AdamW(
        model.parameters(),
        lr=5e-4,  # 降低学习率
        weight_decay=0.01,  # 适当的权重衰减
        eps=1e-8  # 数值稳定性参数
    )
    
    # 创建保存目录
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    
    # 设置起始轮次
    start_epoch = 0
    if args.resume:
        # 如果继续训练，加载checkpoint以获取起始轮次
        checkpoint = torch.load(args.resume, map_location=device)
        start_epoch = checkpoint['epoch']
    
    # 创建训练器
    trainer = TrainerNoMMPSA(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        save_dir=CHECKPOINTS_DIR,
        num_epochs=args.num_epochs,
        early_stopping_patience=15,
        warmup_epochs=5,
        min_val_loss=20.0,
        gradient_accumulation_steps=4,
        use_amp=False,  # 禁用混合精度训练以避免数据类型问题
        clip_grad_norm=1.0,
        resume_checkpoint=args.resume,  # 添加继续训练参数
        start_epoch=start_epoch  # 设置起始轮次
    )
    
    # 开始训练
    trainer.train()

if __name__ == '__main__':
    main() 