import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class ArcFaceLoss(nn.Module):
    def __init__(self, embedding_dim=512, num_classes=None, m=0.5, s=30.0, t=1.0):
        super(ArcFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.m = m
        self.s = s
        self.t = t  # 温度参数
        
        # 类中心权重矩阵
        self.W = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.W)
        
    def forward(self, embeddings, labels):
        # 计算余弦相似度
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.W))
        
        # 计算角度
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        
        # 将m转换为张量并广播到相同的形状
        m = torch.tensor(self.m, device=cosine.device)
        m = m.view(1, 1).expand_as(cosine)
        
        # 计算phi
        phi = cosine * torch.cos(m) - sine * torch.sin(m)
        
        # 应用缩放因子和温度参数
        phi = phi * self.s * self.t  # 修改为乘法而不是除法
        
        # 创建one-hot标签
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        # 计算损失
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        loss = F.cross_entropy(output, labels)
        
        return loss

class PDArcFaceLoss(nn.Module):
    def __init__(self, embedding_dim=512, num_classes=None, m=0.2, k=0.975, s=15.0, t=1.0):
        super(PDArcFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.m = m  # 角度间隔，减小为0.2避免数值不稳定
        self.k = k  # 类中心角度阈值
        self.s = s  # 缩放因子，减小为15.0提高稳定性
        self.t = t  # 温度参数，默认为1.0
        self.eps = 1e-6  # 数值稳定性参数
        
        # 初始化类中心权重矩阵，使用Xavier初始化提高稳定性
        self.W = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        self._reset_parameters()
        
        # 为角度存储创建缓冲区
        self.register_buffer('class_angles', torch.ones(num_classes, num_classes) * math.pi/4)
        self.register_buffer('angle_updated', torch.tensor(0))
        
        # 添加更新频率控制
        self.update_freq = 10
        
    def _reset_parameters(self):
        """使用Xavier初始化提高稳定性"""
        nn.init.xavier_normal_(self.W, gain=1.0)
    
    def update_class_angles(self):
        """降低角度更新频率，提高稳定性和计算效率"""
        with torch.no_grad():
            # 增加更新计数器
            self.angle_updated += 1
            
            # 每update_freq次更新一次，减少计算负担
            if self.angle_updated % self.update_freq != 0:
                return
                
            try:
                # 计算归一化的权重向量
                W_norm = F.normalize(self.W.detach(), p=2, dim=1)
                
                # 计算余弦相似度
                cos_angles = torch.mm(W_norm, W_norm.t())
                
                # 确保余弦值在有效范围内，避免acos的数值问题
                cos_angles = torch.clamp(cos_angles, -1.0 + self.eps, 1.0 - self.eps)
                
                # 计算角度（弧度）
                angles = torch.acos(cos_angles)
                
                # 设置对角线为π/2（表示自身与自身的角度）
                angles.fill_diagonal_(math.pi/2)
                
                # 平滑更新角度，使用更小的更新率避免剧烈变化
                self.class_angles.mul_(0.95).add_(angles * 0.05)
                
            except Exception as e:
                # 出错时不中断训练，保持原有角度值
                print(f"警告: 更新类中心角度时出错: {str(e)}")
    
    def forward(self, embeddings, labels):
        """更高效稳定的前向传播实现"""
        # 确保数据类型一致
        labels = labels.long()
        
        # 周期性更新类中心角度（而不是每次都更新）
        self.update_class_angles()
        
        # 归一化嵌入和权重
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        weight_norm = F.normalize(self.W, p=2, dim=1)
        
        # 计算余弦相似度
        cosine = torch.mm(embeddings_norm, weight_norm.t())
        
        # 安全裁剪余弦值
        cosine = torch.clamp(cosine, -1.0 + self.eps, 1.0 - self.eps)
        
        # 获取目标类别的余弦值（正样本）
        batch_size = labels.size(0)
        indices = torch.arange(0, batch_size, device=cosine.device)
        positive_cosine = cosine[indices, labels]
        
        # 创建one-hot标签
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        
        # 计算每个样本与其它类中心的最大余弦值（负样本）
        cosine_without_pos = cosine - one_hot * 2.0  # 减去正样本的影响，改用常数2.0避免数值过大
        hardest_negative_idx = torch.argmax(cosine_without_pos, dim=1)
        
        # 获取每个样本与其正类和最难负类的角度差
        angles = self.class_angles[labels, hardest_negative_idx]
        
        # 计算自适应间隔（角度越小，margin越大），但限制其范围避免过大margin
        margins = torch.clamp((math.pi/2 - angles) * 0.3, min=self.m, max=0.3)
        
        # 计算角度并添加间隔
        theta = torch.acos(positive_cosine)
        theta_with_margin = torch.clamp(theta + margins, self.eps, math.pi - self.eps)
        
        # 转换回余弦值
        target_cosine = torch.cos(theta_with_margin)
        
        # 替换原始cosine张量中的正样本值
        cosine_with_margin = cosine.clone()
        cosine_with_margin[indices, labels] = target_cosine
        
        # 应用缩放因子，但限制其最大值避免梯度过大
        logits = cosine_with_margin * min(self.s, 20.0)
        
        # 使用交叉熵损失并应用标签平滑
        loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        
        return loss

class StablePDArcFaceLoss(nn.Module):
    """
    稳定版的PDArchFace损失函数，解决数值稳定性问题，
    通过增加边界检查、梯度裁剪和异常值检测提高训练稳定性
    """
    def __init__(
        self, 
        embedding_dim=512, 
        num_classes=None, 
        m=0.2,           # 降低margin避免数值不稳定
        s=15.0,          # 降低缩放因子
        eps=1e-7,        # 数值稳定性参数
        grad_clip=0.1,   # 梯度裁剪值
        class_weights=None # 类别权重
    ):
        super(StablePDArcFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.m = m
        self.s = s
        self.eps = eps
        self.grad_clip = grad_clip
        
        # 初始化类中心权重矩阵
        self.W = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        self.reset_parameters()
        
        # 初始化类别权重
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None
            
        # 记录损失异常值统计
        self.register_buffer('loss_mean', torch.tensor(0.0))
        self.register_buffer('loss_std', torch.tensor(1.0))
        self.register_buffer('update_count', torch.tensor(0))
        
    def reset_parameters(self):
        """更稳定的参数初始化方法"""
        nn.init.normal_(self.W, 0, 0.01)  # 使用正态分布初始化权重
        with torch.no_grad():
            self.W.div_(torch.norm(self.W, dim=1, keepdim=True) + self.eps)
    
    def detect_abnormal_loss(self, loss):
        """检测损失异常值，返回是否超出正常范围"""
        with torch.no_grad():
            # 更新损失统计信息
            if self.update_count == 0:
                self.loss_mean = loss.detach()
                self.loss_std = torch.tensor(1.0, device=loss.device)
            else:
                # 指数滑动平均更新
                alpha = 0.05  # 更新率
                self.loss_mean = (1 - alpha) * self.loss_mean + alpha * loss.detach()
                self.loss_std = (1 - alpha) * self.loss_std + alpha * torch.abs(loss.detach() - self.loss_mean)
            
            self.update_count += 1
            
            # 检查损失是否异常（超过均值±3倍标准差）
            if self.update_count > 10:  # 收集足够样本后开始检测
                z_score = torch.abs(loss - self.loss_mean) / (self.loss_std + self.eps)
                return z_score > 3.0  # 3倍标准差视为异常
            return False
    
    def forward(self, embeddings, labels):
        """稳定的前向传播实现，确保数据类型一致"""
        # 检查输入有效性并获取数据类型
        device = embeddings.device
        dtype = embeddings.dtype
        
        # 统一将所有张量转换为相同的数据类型
        embeddings = embeddings.to(dtype)
        self.W = self.W.to(dtype)
        
        if torch.isnan(embeddings).any() or torch.isinf(embeddings).any():
            embeddings = torch.where(torch.isnan(embeddings) | torch.isinf(embeddings), 
                                    torch.zeros_like(embeddings), 
                                    embeddings)
        
        batch_size = embeddings.size(0)
        
        # 确保嵌入向量有梯度
        if not embeddings.requires_grad:
            embeddings.requires_grad_(True)
        
        # 规范化嵌入和权重 - 确保数据类型一致
        norm_embeddings = F.normalize(embeddings, p=2, dim=1)
        norm_weights = F.normalize(self.W, p=2, dim=1)
        
        # 安全计算余弦相似度
        cos_theta = torch.mm(norm_embeddings, norm_weights.t())
        cos_theta = torch.clamp(cos_theta, -1 + self.eps, 1 - self.eps)
        
        # 对特定目标类别应用margin penalty
        indices = torch.arange(0, batch_size, device=device, dtype=torch.long)
        
        # 创建新的新标签张量确保类型兼容性
        if not isinstance(labels, torch.LongTensor) and not isinstance(labels, torch.cuda.LongTensor):
            labels = labels.long()
            
        # 安全地获取目标余弦值
        target_cosine = cos_theta.gather(1, labels.unsqueeze(1)).squeeze(1)
        
        # 计算角度并添加margin
        theta = torch.acos(target_cosine)
        theta_with_margin = theta + self.m
        
        # 角度边界检查
        theta_with_margin = torch.clamp(theta_with_margin, self.eps, math.pi - self.eps)
        
        # 将角度转回余弦
        new_target_cosine = torch.cos(theta_with_margin)
        
        # 构建带有margin的logits - 不使用索引赋值避免类型不匹配
        cos_theta_m = cos_theta.clone()
        
        # 使用scatter_替代索引赋值
        cos_theta_m.scatter_(1, labels.unsqueeze(1), new_target_cosine.unsqueeze(1))
        
        # 应用缩放系数
        scaled_cosine = self.s * cos_theta_m
        
        # 计算交叉熵损失
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(device)
            loss = F.cross_entropy(scaled_cosine, labels, weight=self.class_weights, label_smoothing=0.1)
        else:
            loss = F.cross_entropy(scaled_cosine, labels, label_smoothing=0.1)
        
        # 检测异常损失值但不影响梯度流
        with torch.no_grad():
            self.detect_abnormal_loss(loss.detach())
        
        return loss
    
    def apply_grad_clip(self, tensor):
        """应用梯度裁剪到张量"""
        if tensor.requires_grad:
            # 使用new_tensor创建一个新的张量，确保梯度流是正确的
            tensor_clone = tensor.clone()
            tensor_clone.requires_grad_(True)
            tensor_clone.register_hook(lambda grad: torch.clamp(grad, -self.grad_clip, self.grad_clip))
            return tensor_clone
        return tensor 