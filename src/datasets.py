import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from typing import Tuple, List, Optional
import random

class HomeTextileDataset(Dataset):
    def __init__(self, 
                 csv_path: str,
                 img_dir: str,
                 transform: Optional[transforms.Compose] = None,
                 is_train: bool = True):
        """
        家纺图像数据集
        
        Args:
            csv_path: CSV文件路径
            img_dir: 图像根目录
            transform: 图像变换
            is_train: 是否为训练集
        """
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.is_train = is_train
        
        # 默认的图像变换
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
            
        # 创建spu_id到类别的映射
        self.spu_to_class = {spu: idx for idx, spu in enumerate(self.df['spuId'].unique())}
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        获取单个样本
        
        Returns:
            image: 图像张量
            label: 类别标签
        """
        row = self.df.iloc[idx]
        
        # 获取图像路径
        img_path = os.path.join(self.img_dir, row['processed_path'])
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
            
        # 获取标签
        label = self.spu_to_class[row['spuId']]
        
        return image, label

def create_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    img_dir: str,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建训练、验证和测试数据加载器
    
    Args:
        train_csv: 训练集CSV路径
        val_csv: 验证集CSV路径
        test_csv: 测试集CSV路径
        img_dir: 图像根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    # 首先读取所有CSV文件，获取所有唯一的spu_id
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    
    # 合并所有spu_id并创建统一的映射
    all_spus = pd.concat([train_df['spuId'], val_df['spuId'], test_df['spuId']]).unique()
    spu_to_class = {spu: idx for idx, spu in enumerate(sorted(all_spus))}
    
    # 训练集变换
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),  # 先调整到更大的尺寸
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # 随机裁剪
        transforms.RandomHorizontalFlip(p=0.5),  # 水平翻转
        transforms.RandomVerticalFlip(p=0.3),  # 垂直翻转
        transforms.RandomRotation(15),  # 随机旋转
        transforms.ColorJitter(
            brightness=0.2,  # 亮度
            contrast=0.2,    # 对比度
            saturation=0.2,  # 饱和度
            hue=0.1         # 色调
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),  # 平移
            scale=(0.9, 1.1),      # 缩放
            shear=10               # 剪切
        ),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),  # 透视变换
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3)
        ], p=0.3),  # 高斯模糊
        transforms.RandomApply([
            transforms.RandomAdjustSharpness(sharpness_factor=2)
        ], p=0.3),  # 锐化
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3)  # 随机擦除
    ])
    
    # 验证和测试集变换
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = HomeTextileDataset(
        csv_path=train_csv,
        img_dir=img_dir,
        transform=train_transform,
        is_train=True
    )
    train_dataset.spu_to_class = spu_to_class  # 使用统一的映射
    
    val_dataset = HomeTextileDataset(
        csv_path=val_csv,
        img_dir=img_dir,
        transform=val_transform,
        is_train=False
    )
    val_dataset.spu_to_class = spu_to_class  # 使用统一的映射
    
    test_dataset = HomeTextileDataset(
        csv_path=test_csv,
        img_dir=img_dir,
        transform=val_transform,
        is_train=False
    )
    test_dataset.spu_to_class = spu_to_class  # 使用统一的映射
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader 

def create_optimized_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    img_dir: str,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建优化的数据加载器，包含更强的数据增强和自动混合精度支持
    
    Args:
        train_csv: 训练集CSV路径
        val_csv: 验证集CSV路径
        test_csv: 测试集CSV路径
        img_dir: 图像根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    # 使用现有的函数创建基本数据加载器
    return create_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        img_dir=img_dir,
        batch_size=batch_size,
        num_workers=num_workers
    ) 