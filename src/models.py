import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights

class ConvBNSiLU(nn.Module):
    """Conv + BN + SiLU 模块""" 
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0):
        super(ConvBNSiLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU(inplace=True)
        
    def forward(self, x):
        return self.silu(self.bn(self.conv(x)))

class MMPSA(nn.Module):
    """Multi-scale Multi-pooling Spatial Attention 模块"""
    def __init__(self, in_channels):
        super(MMPSA, self).__init__()
        
        # 特征转换层
        self.f_cbs = ConvBNSiLU(in_channels, in_channels)
        
        # 多尺度池化层
        self.pool5 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.pool9 = nn.MaxPool2d(kernel_size=9, stride=1, padding=4)
        self.pool13 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)
        
        # 注意力权重生成层
        self.attention = nn.Sequential(
            ConvBNSiLU(in_channels * 3, in_channels),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 特征转换
        feat = self.f_cbs(x)
        
        # 多尺度池化
        pool5 = self.pool5(feat)
        pool9 = self.pool9(feat)
        pool13 = self.pool13(feat)
        
        # 特征拼接
        concat_feat = torch.cat([pool5, pool9, pool13], dim=1)
        
        # 生成注意力权重
        attention = self.attention(concat_feat)
        
        # 应用注意力
        out = x * attention
        
        return out

class HomeTextileNet(nn.Module):
    def __init__(self, embedding_dim=512, dropout_rate=0.5):
        super(HomeTextileNet, self).__init__()
        
        # 加载预训练的ResNet50作为backbone
        self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        
        # 提取ResNet50的各个层
        self.conv1 = self.backbone.conv1
        self.bn1 = self.backbone.bn1
        self.relu = self.backbone.relu
        self.maxpool = self.backbone.maxpool
        self.layer1 = self.backbone.layer1
        self.layer2 = self.backbone.layer2
        self.layer3 = self.backbone.layer3
        self.layer4 = self.backbone.layer4
        
        # 添加MMPSA模块
        self.mmpsa = MMPSA(2048)  # ResNet50的layer4输出通道数为2048
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 添加Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # 添加嵌入层
        self.embedding = nn.Sequential(
            nn.Linear(2048, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )
        
    def forward(self, x):
        # 特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 应用MMPSA
        x = self.mmpsa(x)
        
        # 全局平均池化
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        # 应用Dropout
        x = self.dropout(x)
        
        # 生成嵌入向量
        embeddings = self.embedding(x)
        
        # 手动L2归一化，保留梯度
        norm = torch.norm(embeddings, p=2, dim=1, keepdim=True).clamp(min=1e-7)
        embeddings = embeddings / norm
        
        return embeddings

class HomeTextileNetNoMMPSA(nn.Module):
    def __init__(self, embedding_dim=512, dropout_rate=0.2):
        super(HomeTextileNetNoMMPSA, self).__init__()
        
        # 使用ResNet50作为骨干网络
        self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        
        # 移除原始的全连接层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # 全局平均池化替代MMPSA
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 添加dropout以提高泛化能力
        self.dropout = nn.Dropout(dropout_rate)
        
        # 投影层
        self.fc = nn.Linear(2048, embedding_dim)
        
        # L2归一化
        self.l2norm = lambda x: nn.functional.normalize(x, p=2, dim=1)
        
    def forward(self, x):
        # 特征提取
        features = self.backbone(x)
        
        # 全局池化
        pooled = self.global_pool(features).view(features.size(0), -1)
        
        # 应用dropout
        pooled = self.dropout(pooled)
        
        # 投影到嵌入空间
        embeddings = self.fc(pooled)
        
        # L2归一化
        embeddings = self.l2norm(embeddings)
        
        return embeddings 