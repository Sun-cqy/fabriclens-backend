# FabricLens 后端服务

这是FabricLens图像相似性搜索项目的后端部分，包含深度学习模型训练和API服务器。

## 项目结构

- `src/`: 源代码文件夹
  - `models.py`: 深度学习模型定义 (基于PyTorch的HomeTextileNet)
  - `train.py`: 模型训练脚本
  - `evaluate.py`: 模型评估脚本
  - `datasets.py`: 数据集加载器
  - `losses.py`: 损失函数实现 (例如ArcFaceLoss, PDArcFaceLoss)
  - `api_server.py`: API服务器实现 (基于Flask)
  - `db_storage.py`: SQLite数据库管理模块 (图像、用户、收藏等)
  - `batch_analyze_images.py`: 批量分析图像（颜色、风格、材质、图案）并更新数据库的脚本
  - `build_feature_index.py`: 从数据库图像提取特征并构建Faiss索引的脚本
  - `sync_db_json.py`: 将SQLite数据库内容同步到JSON文件的脚本
  - `__init__.py`: 后端包初始化文件
- `checkpoints/`: 模型检查点保存目录
- `dataset/`: 数据集CSV文件
- `data/`: 图像数据库和索引存储目录

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA (可选，用于GPU加速)

## 安装

1. 创建虚拟环境（可选但推荐）：

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或者
venv\Scripts\activate  # Windows
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python src/train.py --train_csv dataset/basic_train_processed.csv --val_csv dataset/basic_val_processed.csv --img_dir path/to/images --save_dir checkpoints
```

### 评估模型

```bash
python src/evaluate.py --model_path checkpoints/best_model.pth --test_csv dataset/basic_test_processed.csv --img_dir path/to/images
```

### 构建特征索引

（请确保数据库中已有图像数据，并且模型已训练或已准备好）
```bash
python src/build_feature_index.py --model checkpoints/best.pth --db data/image_database.db --output data/feature_index.bin
```

### 批量分析图像属性

（请确保特征索引已构建，或特征已提取到数据库）
```bash
python src/batch_analyze_images.py --db data/image_database.db --images data/uploads --model checkpoints/best.pth
# 可选参数:
# --force : 强制重新分析所有图像
# --skip-feature-extraction : 跳过特征提取，只使用数据库中已有的特征向量
```

### 同步数据库到JSON (可选备份)

```bash
python src/sync_db_json.py
```

### 启动API服务器

```bash
python src/api_server.py
```

默认情况下，服务器将在 http://localhost:8080 上运行。

## API接口

### 用户认证

- `POST /auth/register`: 用户注册
  - 请求体: `{"username": "user", "password": "password", "email": "user@example.com"}`
- `POST /auth/login`: 用户登录
  - 请求体: `{"username": "user", "password": "password"}`
- `POST /auth/refresh-token`: 刷新JWT令牌 (需要有效的旧令牌)
- `GET /user/info`: 获取当前用户信息 (需要认证)
- `POST /user/update`: 更新用户信息 (需要认证)
  - 请求体: `{"email": "new_email@example.com", "avatar": "base64_encoded_image_data"}` (可更新字段视实现而定)

### 图像管理

- `POST /images/add`: 添加图像到数据库 (需要认证)
  - 需要一个名为"image"的文件和一个可选的"metadata"字段(JSON字符串)
- `GET /api/images/details/{image_id}`: 获取图像详情 (需要认证)
- `POST /image/analyze`: 图像分析 (需要认证)
  - 请求体: `{"imageUrl": "image_url_or_path_on_server"}` 或上传图像文件
- `GET /images/<path:filename>`: 获取服务器上存储的图像文件 (例如: `/images/uploads/some_image.jpg`)
- `GET /direct-image/<path:filename>`: 直接从原始图像目录提供图像 (路径相对于`ORIGINAL_IMG_FOLDER`)

### 图像搜索

- `POST /search/similar`: 搜索相似图像 (需要认证)
  - 可以上传图像文件或者提供已存在图像的URL或ID
  - 可选参数: `"top_k"` (返回结果数量), `"image_id"` (基于指定ID搜索)
- `GET /images/{image_id}/similar`: 获取指定ID图像的相似图像 (需要认证)
  - 可选参数: `top_k`

### 用户收藏

- `GET /favorites`: 获取当前用户的收藏列表 (需要认证)
- `POST /favorites/add/{image_id}`: 添加图像到收藏 (需要认证)
- `POST /favorites/remove/{image_id}`: 从收藏中移除图像 (需要认证)

### 其他

- `GET /images/default_image.jpg`: 获取默认图片

## 配置

所有主要配置均在`src/api_server.py`文件的开头定义，包括：

- `UPLOAD_FOLDER`: 上传文件存储目录
- `ORIGINAL_IMG_FOLDER`: 原始图片存储目录 (用于 `direct-image` 端点)
- `ALLOWED_EXTENSIONS`: 允许上传的文件扩展名
- `MODEL_PATH`: 深度学习模型检查点路径 (`best.pth`)
- `ALTERNATIVE_MODEL_PATH`: 备用模型路径
- `IMAGE_DATABASE`: SQLite数据库文件路径 (`image_database.db`)
- `ALTERNATIVE_DATABASE_PATH`: 备用JSON数据库路径 (旧版或备份)
- `FEATURE_INDEX_PATH`: Faiss特征索引文件路径 (`feature_index.bin`)
- `FEATURE_INDEX_IDS_PATH`: Faiss特征索引对应的图像ID列表文件 (`feature_index_ids.json`)
- `JWT_SECRET_KEY`: JWT签名密钥
- `JWT_EXPIRATION_HOURS`: JWT令牌有效时间（小时）

其他配置可能包括日志设置、各种操作的时间间隔等。 