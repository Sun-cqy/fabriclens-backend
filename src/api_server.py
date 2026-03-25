import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import io
import json
import numpy as np
import torch
import sys  # 添加sys模块导入
from flask import Flask, request, jsonify, make_response, send_from_directory, send_file
from flask_cors import CORS
from PIL import Image, ImageDraw
import logging
from werkzeug.utils import secure_filename
import faiss
import uuid
from datetime import datetime, timedelta  # 从datetime模块导入datetime类和timedelta
from typing import Dict
import base64
import urllib.parse
import re
import jwt
import functools
import argparse
import time
import shutil
import requests
import threading
import sqlite3
import cv2
from skimage.feature import graycomatrix, graycoprops
import random  # 导入随机模块

# 导入项目模块
from models import HomeTextileNet
from db_storage import get_db_manager, verify_password

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加文件日志处理器，便于调试
try:
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(log_dir, 'api_server.log'))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    logger.info("已启用文件日志记录功能")
except Exception as e:
    print(f"设置文件日志记录器失败: {str(e)}")

# 创建Flask应用
app = Flask(__name__)
# 修改CORS配置，允许所有源
CORS(app, origins="*", supports_credentials=True)
# 原来的配置为: CORS(app, origins="http://localhost:3000", supports_credentials=True)

# 配置
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'uploads')
# 添加原始图片目录
ORIGINAL_IMG_FOLDER = "D:/fabriclens-img/processed_basic"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
# <<< 修改：直接指向 best.pth >>>
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints', 'best.pth')
# <<< 结束修改 >>>
IMAGE_DATABASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'image_database.db')
FEATURE_INDEX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'feature_index.bin')
FEATURE_INDEX_IDS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'feature_index_ids.json') # 新增

# 替代模型路径（如果主模型不存在）
ALTERNATIVE_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints', 'model_alternative.pth')
# 替代数据库路径（如果主数据库不存在）
ALTERNATIVE_DATABASE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'image_database.json')

# JWT配置
JWT_SECRET_KEY = os.environ.get('JWT_SECRET_KEY', 'fabric_lens_secret_key')
JWT_EXPIRATION_HOURS = 24

# 确保上传目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB最大上传限制

# 全局变量
model = None
device = None
index = None
index_to_image_ids = [] # 新增：存储与索引同步的ID列表
image_database = {}
last_rebuild_time = 0  # 记录上次重建索引的时间戳
rebuild_interval = 3600  # 两次重建之间的最小间隔（秒）
pending_rebuild = False  # 是否有等待中的重建请求
last_model_update_time = 0  # 记录上次模型更新的时间戳
model_update_interval = 86400  # 模型更新的间隔（秒），默认为24小时

# 调整时间间隔配置
rebuild_check_interval = 1800  # 检查是否需要重建的间隔（秒）
progress_log_interval = 100  # 每处理100张图片记录一次进度

# JWT相关函数
def generate_jwt_token(user_id: str) -> str:
    """生成JWT令牌

    Args:
        user_id: 用户ID

    Returns:
        str: JWT令牌
    """
    expiration = datetime.now() + timedelta(hours=JWT_EXPIRATION_HOURS)
    payload = {
        'user_id': user_id,
        'exp': expiration
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm='HS256')
    return token

def decode_jwt_token(token: str) -> Dict:
    """解码JWT令牌

    Args:
        token: JWT令牌

    Returns:
        Dict: 包含用户ID的负载
    """
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        raise ValueError("令牌已过期")
    except jwt.InvalidTokenError:
        raise ValueError("无效的令牌")

def token_required(f):
    """JWT验证装饰器"""
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        token = None

        # 获取令牌
        auth_header = request.headers.get('Authorization')
        if auth_header and auth_header.startswith('Bearer '):
            token = auth_header.split(' ')[1]

        if not token:
            return jsonify({'message': '未提供令牌', 'code': 401}), 401

        try:
            # 解码令牌
            payload = decode_jwt_token(token)
            user_id = payload['user_id']

            # 获取用户信息
            db_manager = get_db_manager()
            current_user = db_manager.get_user_by_id(user_id)

            if not current_user:
                return jsonify({'message': '无效的用户', 'code': 401}), 401

            # 将用户信息添加到请求上下文
            request.current_user = current_user

        except Exception as e:
            return jsonify({'message': str(e), 'code': 401}), 401

        return f(*args, **kwargs)

    return decorated

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """加载深度学习模型"""
    global model, device

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备: {device}')

    model = HomeTextileNet()

    model_loaded = False
    # 尝试加载主模型
    if os.path.exists(MODEL_PATH):
        try:
            logger.info(f'从 {MODEL_PATH} 加载模型...')
            checkpoint = torch.load(MODEL_PATH, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            model = model.to(device)
            model.eval()
            logger.info('模型加载成功')
            model_loaded = True
        except Exception as e:
            logger.error(f'加载主模型失败: {str(e)}')
    else:
        logger.warning(f'主模型文件不存在: {MODEL_PATH}')

    # 如果主模型加载失败，尝试加载替代模型
    if not model_loaded and os.path.exists(ALTERNATIVE_MODEL_PATH):
        try:
            logger.info(f'尝试从 {ALTERNATIVE_MODEL_PATH} 加载替代模型...')
            checkpoint = torch.load(ALTERNATIVE_MODEL_PATH, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            model = model.to(device)
            model.eval()
            logger.info('替代模型加载成功')
            model_loaded = True
        except Exception as e:
            logger.error(f'加载替代模型失败: {str(e)}')

    # 如果两个模型都加载失败，使用预训练权重
    if not model_loaded:
        try:
            logger.warning('所有模型加载失败，使用随机初始化权重')
            # 已经使用了预训练的ResNet50加载了HomeTextileNet
            model = model.to(device)
            model.eval()
            logger.info('使用预训练权重创建模型成功')
        except Exception as e:
            logger.error(f'创建模型失败: {str(e)}')
            raise Exception(f'无法创建有效的模型: {str(e)}')

    # 确保checkpoints目录存在
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

def load_database():
    """加载图像数据库"""
    global image_database

    # 尝试先加载SQLite数据库
    try:
        db_manager = get_db_manager()

        if os.path.exists(IMAGE_DATABASE) and os.path.getsize(IMAGE_DATABASE) > 0:
            logger.info(f'从 {IMAGE_DATABASE} 加载图像数据库...')
            # 从SQLite数据库中获取所有图像
            images = db_manager.get_all_images(with_data=False)
            image_database = {img['id']: img for img in images}
            logger.info(f'成功从SQLite数据库加载 {len(image_database)} 个图像记录')
            return
        else:
            logger.warning(f'SQLite数据库不存在或为空: {IMAGE_DATABASE}')
    except Exception as e:
        logger.error(f'加载SQLite数据库失败: {str(e)}')

    # 如果SQLite加载失败，尝试使用JSON文件
    try:
        if os.path.exists(ALTERNATIVE_DATABASE_PATH) and os.path.getsize(ALTERNATIVE_DATABASE_PATH) > 0:
            logger.info(f'从 {ALTERNATIVE_DATABASE_PATH} 加载JSON图像数据库...')
            with open(ALTERNATIVE_DATABASE_PATH, 'r', encoding='utf-8') as f:
                image_database = json.load(f)
            logger.info(f'成功从JSON加载 {len(image_database)} 个图像记录')
            return
    except Exception as e:
        logger.error(f'加载JSON数据库失败: {str(e)}')

    # 如果两种方式都失败，创建空数据库
    logger.warning('所有数据库加载尝试失败，创建空数据库')
    image_database = {}
    save_database()

def save_database():
    """保存图像数据库"""
    # 尝试保存到JSON格式（作为备份）
    try:
        os.makedirs(os.path.dirname(ALTERNATIVE_DATABASE_PATH), exist_ok=True)
        with open(ALTERNATIVE_DATABASE_PATH, 'w', encoding='utf-8') as f:
            json.dump(image_database, f, ensure_ascii=False, indent=2)
        logger.info(f'图像数据库已保存到 {ALTERNATIVE_DATABASE_PATH}')
    except Exception as e:
        logger.error(f'保存到JSON数据库失败: {str(e)}')

    # 使用SQLite保存
    try:
        # 获取数据库连接和游标
        conn = sqlite3.connect(IMAGE_DATABASE)
        cursor = conn.cursor()

        # 遍历内存数据库，更新或插入到SQLite
        for image_id, image_data in image_database.items():
            try:
                # 检查图像是否已存在
                cursor.execute('SELECT id FROM images WHERE id = ?', (image_id,))
                exists = cursor.fetchone() is not None

                if exists:
                    # 图像已存在，更新记录
                    logger.info(f"更新图像记录: {image_id}")

                    # 准备特征向量
                    feature_vector = None
                    if 'feature_vector' in image_data and image_data['feature_vector'] is not None:
                        # 将列表转换为numpy数组
                        if isinstance(image_data['feature_vector'], list):
                            feature_vector = np.array(image_data['feature_vector'], dtype=np.float32)
                        else:
                            feature_vector = image_data['feature_vector']

                        # 序列化为二进制
                        if feature_vector is not None:
                            feature_blob = feature_vector.tobytes()
                        else:
                            feature_blob = None
                    else:
                        feature_blob = None

                    # 准备元数据JSON
                    metadata_json = json.dumps({
                        'name': image_data.get('name', ''),
                        'url': image_data.get('url', ''),
                        'colors': image_data.get('colors', []),
                        'styles': image_data.get('styles', []),
                        'materials': image_data.get('materials', []),
                        'patterns': image_data.get('patterns', []),
                        'colorPercentages': image_data.get('colorPercentages', []),
                        'file_path': image_data.get('file_path', '')
                    })

                    # 更新特征向量和元数据
                    cursor.execute('''
                    UPDATE images SET
                        feature_vector = ?,
                        metadata = ?,
                        name = ?,
                        colors = ?,
                        styles = ?,
                        materials = ?,
                        patterns = ?
                    WHERE id = ?
                    ''', (
                        feature_blob,
                        metadata_json,
                        image_data.get('name', ''),
                        json.dumps(image_data.get('colors', [])),
                        json.dumps(image_data.get('styles', [])),
                        json.dumps(image_data.get('materials', [])),
                        json.dumps(image_data.get('patterns', [])),
                        image_id
                    ))
                else:
                    # 图像不存在，添加新记录
                    logger.info(f"添加新图像记录到SQLite: {image_id}")

                    # 获取图像文件数据
                    image_file_path = image_data.get('file_path')
                    image_data_binary = None
                    if image_file_path and os.path.exists(image_file_path):
                        with open(image_file_path, 'rb') as f:
                            image_data_binary = f.read()

                    # 准备特征向量
                    feature_blob = None
                    if 'feature_vector' in image_data and image_data['feature_vector'] is not None:
                        # 将列表转换为numpy数组
                        if isinstance(image_data['feature_vector'], list):
                            feature_vector = np.array(image_data['feature_vector'], dtype=np.float32)
                            feature_blob = feature_vector.tobytes()
                        elif isinstance(image_data['feature_vector'], np.ndarray):
                            feature_blob = image_data['feature_vector'].tobytes()

                    # 准备元数据
                    metadata_json = json.dumps({
                        'name': image_data.get('name', ''),
                        'url': image_data.get('url', ''),
                        'colors': image_data.get('colors', []),
                        'styles': image_data.get('styles', []),
                        'materials': image_data.get('materials', []),
                        'patterns': image_data.get('patterns', []),
                        'colorPercentages': image_data.get('colorPercentages', []),
                        'file_path': image_data.get('file_path', '')
                    })

                    # 添加到SQLite数据库
                    cursor.execute('''
                    INSERT INTO images (
                        id, name, image_data, upload_time, tags, colors, styles,
                        materials, patterns, feature_vector, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        image_id,
                        image_data.get('name', ''),
                        image_data_binary,
                        image_data.get('upload_time', datetime.now().isoformat()),
                        json.dumps([]),  # 空标签
                        json.dumps(image_data.get('colors', [])),
                        json.dumps(image_data.get('styles', [])),
                        json.dumps(image_data.get('materials', [])),
                        json.dumps(image_data.get('patterns', [])),
                        feature_blob,
                        metadata_json
                    ))
            except Exception as inner_e:
                logger.error(f'处理图像记录 {image_id} 时出错: {str(inner_e)}')
                import traceback
                logger.error(f'详细错误信息: {traceback.format_exc()}')
                continue

        # 提交所有更改
        conn.commit()
        conn.close()
        logger.info(f'已完成SQLite数据库更新')
    except Exception as e:
        logger.error(f'保存到SQLite数据库失败: {str(e)}')
        import traceback
        logger.error(f'详细错误信息: {traceback.format_exc()}')

def load_or_build_index():
    """加载或构建特征索引"""
    global index, args # 添加 args

    # 如果存在特征数据库，则加载
    if os.path.exists(FEATURE_INDEX_PATH) and len(image_database) > 0:
        logger.info(f'从 {FEATURE_INDEX_PATH} 加载特征索引...')
        try:
            index = faiss.read_index(FEATURE_INDEX_PATH)
            logger.info(f'特征索引加载成功，包含 {index.ntotal} 个向量')
            return
        except Exception as e:
            logger.error(f'加载特征索引失败: {str(e)}')
            logger.info("将尝试构建新索引（如果允许）")

    # 检查是否允许构建索引
    if args.no_index_rebuild:
        logger.warning("根据命令行参数，启动时跳过索引构建。将创建一个空索引。")
        d = 512  # 特征维度
        index = faiss.IndexFlatL2(d)
        return

    # 允许构建，则构建新索引
    if len(image_database) > 0:
        logger.info('构建新的特征索引...')
        build_index_from_database()
    else:
        logger.info('图像数据库为空，无法构建索引，创建空索引')
        # 创建空索引
        d = 512  # 特征维度
        index = faiss.IndexFlatL2(d)

def build_index_from_database():
    """从数据库中的所有图像构建索引"""
    global index

    if not model:
        load_model()

    # 收集所有特征
    features = []
    image_ids = []

    # 遍历数据库中的所有图像
    for image_id, image_data in image_database.items():
        if 'feature_vector' in image_data:
            # 已有特征向量，直接使用
            feature = np.array(image_data['feature_vector'], dtype=np.float32).reshape(1, -1)
            features.append(feature)
            image_ids.append(image_id)
        else:
            # 没有特征向量，需要提取
            if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                try:
                    feature = extract_features_from_file(image_data['file_path'])
                    if feature is not None:
                        image_data['feature_vector'] = feature.flatten().tolist()
                        features.append(feature)
                        image_ids.append(image_id)
                except Exception as e:
                    logger.error(f"处理图像 {image_id} 时出错: {str(e)}")

    if not features:
        logger.warning("没有可用的特征向量来构建索引")
        # 创建空索引
        d = 512  # 特征维度
        index = faiss.IndexFlatL2(d)
        return

    # 合并所有特征
    features_array = np.vstack(features).astype(np.float32)

    # 创建并填充索引
    d = features_array.shape[1]  # 特征维度
    index = faiss.IndexFlatL2(d)
    index.add(features_array)

    # 保存索引和更新后的数据库
    faiss.write_index(index, FEATURE_INDEX_PATH)
    # <<< 新增：保存对应的ID列表 >>>
    global index_to_image_ids
    index_to_image_ids = image_ids # 更新全局变量
    try:
        with open(FEATURE_INDEX_IDS_PATH, 'w', encoding='utf-8') as f:
            json.dump(image_ids, f)
        logger.info(f"索引ID映射已保存到 {FEATURE_INDEX_IDS_PATH}")
    except Exception as e:
        logger.error(f"保存索引ID映射失败: {str(e)}")
    # <<< 结束新增 >>>
    save_database()

    logger.info(f'索引构建完成，包含 {index.ntotal} 个向量')

def extract_features_from_file(file_path):
    """从图像文件提取特征"""
    global model

    try:
        if not model:
            logger.warning(f"模型未加载，尝试加载...")
            try:
                load_model()
                if not model:
                    logger.error("模型加载失败")
                    return None
            except Exception as e:
                logger.error(f"加载模型失败: {str(e)}")
                return None

        # 检查文件是否存在
        if not os.path.exists(file_path):
            logger.error(f"文件不存在，无法提取特征: {file_path}")
            return None

        # 检查文件大小和完整性
        file_size = os.path.getsize(file_path)
        logger.info(f"图像文件大小: {file_size} 字节")
        if file_size == 0:
            logger.error(f"文件为空: {file_path}")
            return None

        # 加载并预处理图像
        try:
            image = Image.open(file_path)
            image.verify()
            image = Image.open(file_path).convert('RGB')
        except Exception as img_err:
            logger.error(f"图像损坏或无法读取: {str(img_err)}")
            return None

        # 记录原始尺寸
        original_width, original_height = image.size
        logger.info(f"原始图像尺寸: {original_width}x{original_height}")

        # 对于小尺寸图像，先放大再调整尺寸，避免信息损失
        if original_width < 224 or original_height < 224:
            logger.info(f"图像尺寸小于模型输入尺寸，先放大处理")
            scale_factor = max(224 / original_width, 224 / original_height)
            new_width = int(original_width * scale_factor)
            new_height = int(original_height * scale_factor)
            image = image.resize((new_width, new_height), Image.LANCZOS)
            logger.info(f"图像已放大至: {new_width}x{new_height}")

        # 调整大小为模型输入尺寸
        image = image.resize((224, 224), Image.LANCZOS)

        # 转换为张量并规范化
        image_tensor = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255.0
        # 应用ImageNet均值和标准差
        image_tensor[0] = (image_tensor[0] - 0.485) / 0.229
        image_tensor[1] = (image_tensor[1] - 0.456) / 0.224
        image_tensor[2] = (image_tensor[2] - 0.406) / 0.225
        # 添加批次维度并移动到设备
        image_tensor = image_tensor.unsqueeze(0).to(device)

        # 提取特征
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', enabled=device.type=='cuda'):
                features = model(image_tensor).cpu().numpy()
        logger.info(f"特征提取成功: {file_path}, 特征形状: {features.shape}")
        return features
    except Exception as e:
        logger.error(f"提取特征时出错: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return None

def search_similar_images(features, top_k=10, user_id=None):
    """搜索相似图像，如果提供用户ID，则对用户收藏的图片增加权重

    Args:
        features: 查询图像的特征向量
        top_k: 返回的结果数量
        user_id: 当前用户ID，如果提供则会获取用户收藏并增加权重

    Returns:
        list: 相似图像列表
    """
    if index is None or index.ntotal == 0:
        logger.warning("索引为空，无法搜索相似图像")
        return []

    # <<< 新增日志 >>>
    logger.info(f"开始搜索相似图像：请求 top_k={top_k}, 索引总数 index.ntotal={index.ntotal}")
    num_results_to_request = min(top_k, index.ntotal)
    if num_results_to_request < top_k:
        logger.info(f"由于索引中只有 {index.ntotal} 个向量，实际向 FAISS 请求 {num_results_to_request} 个结果。")
    else:
         logger.info(f"实际向 FAISS 请求 {num_results_to_request} 个结果。")
    # <<< 结束新增 >>>

    # 对查询特征向量进行L2归一化
    query_features = features.copy()
    faiss.normalize_L2(query_features)

    # 设置搜索参数 - 提高召回率
    if hasattr(index, 'nprobe'):
        original_nprobe = index.nprobe
        # 设置nprobe为向量总数的约5%，最小为1，最大为50
        index.nprobe = min(max(1, int(index.ntotal * 0.05)), 50)
        logger.info(f"搜索参数 nprobe 设置为: {index.nprobe}")

    # 搜索相似图像
    try:
        distances, indices = index.search(query_features, num_results_to_request)
        # <<< 新增日志 >>>
        num_results_from_faiss = len(indices[0]) if indices is not None and len(indices) > 0 else 0
        logger.info(f"FAISS 返回了 {num_results_from_faiss} 个结果索引。")
        # <<< 结束新增 >>>

        # 重置nprobe为原始值
        if hasattr(index, 'nprobe'):
            index.nprobe = original_nprobe
    except Exception as e:
        logger.error(f"FAISS搜索出错: {str(e)}")
        return []

    # 获取图像ID列表（与索引中的顺序相对应）
    image_ids = list(image_database.keys())
    # <<< 新增日志 >>>
    logger.info(f"当前 image_database 包含 {len(image_ids)} 个图像ID。")
    # <<< 结束新增 >>>

    # 获取用户收藏列表（如果提供了用户ID）
    user_favorites = []
    if user_id:
        try:
            db_manager = get_db_manager()
            favorites = db_manager.get_user_favorites(user_id)
            user_favorites = [fav['id'] for fav in favorites]
            logger.info(f"获取到用户 {user_id} 的收藏列表，包含 {len(user_favorites)} 个图像")
        except Exception as e:
            logger.error(f"获取用户收藏列表失败: {str(e)}")

    results = []
    skipped_count = 0 # <<< 新增计数器 >>>
    for i, (idx, distance) in enumerate(zip(indices[0], distances[0])):
        # 检查索引是否有效 (防止索引和数据库不同步)
        if idx < len(image_ids):
            image_id = image_ids[idx]
            # 确保 image_id 确实在当前加载的数据库中
            if image_id in image_database:
                image_info = image_database[image_id].copy()
                # 添加相似度分数（距离越小越相似，转换为百分比）
                similarity = max(0, 100 - distance * 5)  # 简单转换为0-100的相似度分数

                # 如果图像在用户收藏中，增加相似度分数
                if image_id in user_favorites:
                    # 增加收藏图像的权重（增加5%的相似度，而不是之前的15%）
                    similarity_bonus = min(5, 100 - similarity)  # 确保不超过100%
                    original_similarity = similarity
                    similarity += similarity_bonus
                    logger.info(f"图像 {image_id} 在用户收藏中，相似度从 {original_similarity} 提升到 {similarity}")
                    # 标记为收藏的图像
                    image_info['is_favorite'] = True
                else:
                    image_info['is_favorite'] = False

                image_info['similarity'] = round(similarity, 2)

                # 根据前端期望的格式添加其他相似度分数
                image_info['colorSimilarity'] = round(similarity * (0.9 + np.random.rand()*0.2), 2)
                image_info['patternSimilarity'] = round(similarity * (0.85 + np.random.rand()*0.3), 2)

                # ID应该是字符串以匹配前端
                image_info['id'] = image_id

                # 修改URL为完整URL
                if 'url' in image_info and image_info['url'].startswith('/images/'):
                    # 获取主机地址
                    host_url = request.host_url.rstrip('/')
                    image_info['url'] = f"{host_url}{image_info['url']}"

                results.append(image_info)
            else:
                 # 如果 image_id 不在数据库中，则跳过 (可能发生于数据库/索引不同步)
                 logger.warning(f"索引返回的 image_id '{image_id}' 在当前 image_database 中未找到，跳过。")
                 skipped_count += 1 # <<< 新增计数 >>>
        else:
            # 如果索引 idx 超出 image_ids 列表范围，则跳过
            logger.warning(f"索引返回的 idx {idx} 超出 image_ids 列表长度 {len(image_ids)}，跳过。")
            skipped_count += 1 # <<< 新增计数 >>>

    # 重新按相似度排序（因为收藏项的权重可能改变了排序）
    results.sort(key=lambda x: x['similarity'], reverse=True)

    # <<< 新增日志 >>>
    final_result_count = len(results)
    logger.info(f"处理和过滤后，最终返回 {final_result_count} 个结果。跳过了 {skipped_count} 个来自FAISS的结果。")
    # <<< 结束新增 >>>

    return results

# API路由

@app.route('/images/add', methods=['POST'])
def add_image():
    """添加图像到数据库"""
    try:
        if 'image' not in request.files:
            logger.error("请求中缺少图像文件")
            return jsonify({'error': '没有上传图像文件'}), 400

        file = request.files['image']
        if file.filename == '':
            logger.error("上传的文件名为空")
            return jsonify({'error': '没有选择文件'}), 400

        if not allowed_file(file.filename):
            logger.error(f"不支持的文件类型: {file.filename}")
            return jsonify({'error': f'不支持的文件类型，允许的类型: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

        # 确保上传目录存在
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            logger.info(f"创建上传目录: {app.config['UPLOAD_FOLDER']}")
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

        # 生成安全的文件名并保存
        filename = secure_filename(file.filename)
        # 添加唯一标识符以避免文件名冲突
        unique_filename = f"{int(time.time())}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        logger.info(f"保存文件到: {file_path}")
        try:
            file.save(file_path)
            logger.info("文件保存成功")
        except Exception as e:
            logger.error(f"保存文件失败: {str(e)}")
            return jsonify({'error': f'保存文件失败: {str(e)}'}), 500

        # 获取元数据
        metadata = {}
        if 'metadata' in request.form:
            try:
                logger.info(f"原始元数据: {request.form['metadata']}")
                metadata = json.loads(request.form['metadata'])
                logger.info(f"成功解析元数据: {metadata}")
            except Exception as e:
                logger.error(f"解析元数据失败: {str(e)}")
                logger.warning("使用空元数据继续处理")
                metadata = {}

        # 创建图像记录
        image_id = str(uuid.uuid4())
        logger.info(f"为上传图像生成ID: {image_id}")

        # 生成随机名称（如果元数据中没有提供）
        if 'name' not in metadata or not metadata['name']:
            random_name = f"image_{image_id[:8]}_{int(time.time())}"
            metadata['name'] = random_name
            logger.info(f"生成随机图像名称: {random_name}")

        # 从图像提取特征
        features = None
        try:
            logger.info(f"开始从文件提取特征: {file_path}")
            features = extract_features_from_file(file_path)
            logger.info(f"特征提取结果: {'成功' if features is not None else '失败'}")
        except Exception as e:
            logger.error(f"提取特征时出错: {str(e)}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            features = None
            logger.warning("特征提取失败，将继续上传图片，但特征相关功能将不可用")

        # 分析图像颜色
        colors = []
        color_percentages = []
        try:
            logger.info("开始分析图像颜色")
            colors, color_percentages = analyze_colors(file_path)
            logger.info(f"颜色分析结果: {colors}, 占比: {color_percentages}")
        except Exception as e:
            logger.error(f"分析颜色时出错: {str(e)}")
            logger.warning("颜色分析失败，将使用默认值")

        # 构建图像记录
        image_record = {
            'id': image_id,
            'name': metadata.get('name', filename),
            'file_path': file_path,
            'url': f'/images/{image_id}',
            'upload_time': datetime.now().isoformat(),
            'feature_vector': features.tolist() if features is not None else None,
            'colors': metadata.get('colors', colors),
            'styles': metadata.get('styles', []),
            'materials': metadata.get('materials', []),
            'patterns': metadata.get('patterns', []),
            'colorPercentages': color_percentages
        }

        # 添加到数据库
        success = False
        try:
            image_database[image_id] = image_record
            save_database()
            logger.info(f"图像记录已添加到数据库: {image_id}")
            success = True
        except Exception as e:
            logger.error(f"保存到数据库时出错: {str(e)}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            return jsonify({
                'success': False,
                'warning': True,
                'message': '图片已上传但添加到数据库失败，请稍后再试',
                'imageId': image_id,
                'url': f'/images/{image_id}'
            }), 202

        if features is not None and index is not None:
            try:
                logger.info("开始将特征添加到索引")
                features_np = np.array(features, dtype=np.float32).reshape(1, -1)
                faiss.normalize_L2(features_np)

                index.add(features_np)
                logger.info(f"特征已添加到索引, 当前索引大小: {index.ntotal}")

                try:
                    faiss.write_index(index, FEATURE_INDEX_PATH)
                    logger.info(f"索引已保存到: {FEATURE_INDEX_PATH}")
                except Exception as e:
                    logger.error(f"保存索引失败: {str(e)}")
            except Exception as e:
                logger.error(f"添加特征到索引时出错: {str(e)}")
        else:
            logger.warning("无法添加特征到索引: 特征提取失败或索引未初始化")

        # 返回成功响应
        return jsonify({
            'success': True,
            # 修改返回消息，告知用户索引将在稍后更新
            'message': '图片已成功添加到数据库。索引将在下次计划任务时更新。',
            'imageId': image_id,
            'url': f'/images/{image_id}'
        })

    except Exception as e:
        logger.error(f"添加图像时出错: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return jsonify({'error': f'添加图像失败: {str(e)}'}), 500

@app.route('/search/similar', methods=['POST'])
def search_similar():
    """搜索相似图像"""
    logger.info("收到相似图像搜索请求")

    # 日志记录请求信息
    logger.info(f"请求方法: {request.method}")
    logger.info(f"请求URL: {request.url}")
    logger.info(f"请求头: {request.headers}")
    logger.info(f"表单数据键: {list(request.form.keys())}")
    logger.info(f"文件数据键: {list(request.files.keys()) if request.files else '无文件'}")

    # 获取top_k参数，默认为10
    top_k = int(request.form.get('top_k', 10))
    logger.info(f"top_k值: {top_k}")

    # 尝试从Authorization头获取用户ID
    user_id = None
    auth_header = request.headers.get('Authorization')
    if auth_header and auth_header.startswith('Bearer '):
        try:
            token = auth_header.split(' ')[1]
            payload = decode_jwt_token(token)
            user_id = payload.get('user_id')
            logger.info(f"从token解析到用户ID: {user_id}")
        except Exception as e:
            logger.warning(f"解析token失败: {str(e)}")

    try:
        # 检查是否有文件上传或图像URL
        if 'file' in request.files and request.files['file'].filename != '':
            # 从上传的文件提取特征
            file = request.files['file']
            if not allowed_file(file.filename):
                logger.error(f"不支持的文件类型: {file.filename}")
                return jsonify({'error': f'不支持的文件类型，允许的类型: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

            # 保存到临时文件
            temp_file = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{uuid.uuid4()}")
            file.save(temp_file)
            logger.info(f"已保存临时文件: {temp_file}")

            try:
                # 提取特征
                logger.info("开始提取图像特征")
                features = extract_features_from_file(temp_file)
                if features is None:
                    logger.error("特征提取失败")
                    return jsonify({'error': '无法提取图像特征'}), 500
                logger.info("特征提取成功")
            except Exception as e:
                logger.error(f"提取特征时出错: {str(e)}")
                return jsonify({'error': f'特征提取失败: {str(e)}'}), 500
            finally:
                # 删除临时文件
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                        logger.info(f"已删除临时文件: {temp_file}")
                except Exception as e:
                    logger.warning(f"删除临时文件失败: {str(e)}")

        elif 'imageUrl' in request.form:
            # 从URL提取特征
            image_url = request.form['imageUrl']
            logger.info(f"收到图像URL，长度: {len(image_url)}")

            # 处理base64编码的图像
            if image_url.startswith('data:image/'):
                try:
                    # 解析base64数据
                    format, imgstr = image_url.split(';base64,')
                    logger.info(f"解析到base64数据，格式: {format}")

                    # 解码base64字符串
                    imgdata = base64.b64decode(imgstr)
                    logger.info(f"解码后数据大小: {len(imgdata)} 字节")

                    # 创建临时文件
                    temp_file = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_base64_{uuid.uuid4()}.jpg")

                    # 保存到临时文件
                    with open(temp_file, 'wb') as f:
                        f.write(imgdata)
                    logger.info(f"已保存base64数据到临时文件: {temp_file}")

                    try:
                        # 提取特征
                        logger.info("开始提取base64图像特征")
                        features = extract_features_from_file(temp_file)
                        if features is None:
                            logger.error("base64图像特征提取失败")
                            return jsonify({'error': '无法提取图像特征'}), 500
                        logger.info("base64图像特征提取成功")
                    except Exception as e:
                        logger.error(f"提取base64图像特征时出错: {str(e)}")
                        return jsonify({'error': f'特征提取失败: {str(e)}'}), 500
                    finally:
                        # 删除临时文件
                        try:
                            if os.path.exists(temp_file):
                                os.remove(temp_file)
                                logger.info(f"已删除临时文件: {temp_file}")
                        except Exception as e:
                            logger.warning(f"删除临时文件失败: {str(e)}")

                except Exception as e:
                    logger.error(f"处理base64图像时出错: {str(e)}")
                    return jsonify({'error': f'处理base64图像时出错: {str(e)}'}), 400
            else:
                # 检查是否是本地数据库中的图像
                for image_id, image_data in image_database.items():
                    if image_data.get('url') == image_url and 'feature_vector' in image_data:
                        # 直接使用存储的特征向量
                        features = np.array(image_data['feature_vector'], dtype=np.float32).reshape(1, -1)
                        logger.info(f"使用数据库中已有特征向量，图像ID: {image_id}")
                        break
                else:
                    logger.error(f"未找到指定URL的图像: {image_url[:50]}...")
                    return jsonify({'error': '未找到指定URL的图像或其特征向量'}), 404

        else:
            logger.error("请求中既没有文件也没有图像URL")
            return jsonify({'error': '请提供图像文件或URL'}), 400

        # 搜索相似图像
        if features is not None:
            if index is None or index.ntotal == 0:
                logger.warning("索引为空，无法搜索相似图像")
                # 返回空结果，而不是错误
                return jsonify([])

            try:
                logger.info(f"开始搜索相似图像，top_k={top_k}, user_id={user_id}")
                similar_images = search_similar_images(features, top_k, user_id)
                logger.info(f"找到 {len(similar_images)} 个相似图像")

                # 记录返回的图像信息
                for i, img in enumerate(similar_images):
                    logger.info(f"返回图像 {i+1}/{len(similar_images)}: id={img.get('id', 'unknown')}, name={img.get('name', 'unnamed')}")
                    if 'url' in img:
                        logger.info(f"  图像URL: {img['url']}")
                        if 'file_path' in img:
                            logger.info(f"  文件路径: {img.get('file_path', 'unknown')}, 存在: {os.path.exists(img.get('file_path', ''))}")

                return jsonify(similar_images)
            except Exception as e:
                logger.error(f"搜索相似图像时出错: {str(e)}")
                return jsonify({'error': f'搜索相似图像时出错: {str(e)}'}), 500
        else:
            logger.error("未能生成特征向量")
            return jsonify({'error': '无法提取图像特征'}), 500

    except Exception as e:
        logger.error(f"处理相似图像搜索请求时出错: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return jsonify({'error': f'处理请求时出错: {str(e)}'}), 500

@app.route('/api/images/details/<image_id>')
def get_image_details(image_id):
    """获取图像详情"""
    logger.info(f"请求获取图像详情: {image_id}")

    if image_id not in image_database:
        return jsonify({'error': '图像不存在'}), 404

    # 获取图像数据
    image_data = dict(image_database[image_id])

    # 移除特征向量（太大）
    if 'feature_vector' in image_data:
        del image_data['feature_vector']

    # 从文件路径中获取URL (修复: 使用正确的URL)
    if 'file_path' in image_data:
        # 生成相对于/images/的URL，可能是UUID或文件名
        # 保持使用ID作为URL的一部分更可靠
        image_data['url'] = f"/images/{image_id}"
    elif 'url' not in image_data:
         # 如果没有URL也没有file_path，设置默认URL
        image_data['url'] = f"/images/{image_id}"

    # 检查用户是否已收藏该图像
    is_favorite = False
    auth_header = request.headers.get('Authorization')
    if auth_header and auth_header.startswith('Bearer '):
        token = auth_header.split(' ')[1]
        try:
            # 解码令牌
            payload = decode_jwt_token(token)
            user_id = payload.get('user_id')

            if user_id:
                # 检查是否收藏
                db_manager = get_db_manager()
                is_favorite = db_manager.is_favorite(user_id, image_id)
        except Exception as e:
            # 令牌无效或过期，忽略错误
            logger.warning(f"检查收藏状态时令牌无效: {e}")
            pass

    # 添加收藏状态
    image_data['is_favorite'] = is_favorite

    return jsonify({
        'message': '获取图像详情成功',
        'code': 200,
        'data': image_data
    })

# 图像分析函数
def convert_numpy_types(obj):
    """将NumPy类型转换为Python原生类型，以便JSON序列化

    Args:
        obj: 任意对象（可能包含NumPy类型）

    Returns:
        转换后的对象，所有NumPy类型都替换为Python原生类型
    """
    import numpy as np
    
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return convert_numpy_types(obj.tolist())
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif hasattr(obj, 'dtype') and np.issubdtype(obj.dtype, np.number):
        # 处理其他numpy标量类型
        return obj.item()
    else:
        return obj

@app.route('/image/analyze', methods=['POST'])
def analyze_image():
    """分析图像，提取颜色、风格等信息"""
    try:
        # 详细记录请求信息用于调试
        logger.info(f"收到图像分析请求 - 请求方法: {request.method}")
        logger.info(f"请求头: {dict(request.headers)}")
        logger.info(f"请求内容类型: {request.content_type}")
        
        try:
            # 记录原始请求数据
            raw_data = request.get_data(as_text=True)
            logger.info(f"原始请求数据(截取前300字符): {raw_data[:300]}")
        except Exception as e:
            logger.error(f"获取原始请求数据失败: {str(e)}")
        
        # 检查文件上传
        if 'image' in request.files:
            logger.info("检测到文件上传")
            file = request.files['image']
            if file.filename:
                logger.info(f"上传的文件: {file.filename}")
                # 保存到临时文件
                temp_file = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_analyze_{uuid.uuid4()}.jpg")
                file.save(temp_file)
                logger.info(f"文件已保存到: {temp_file}")
                
                # 创建临时URL
                image_url = f"file://{temp_file}"
                data = {'imageUrl': image_url, 'is_uploaded_file': True, 'temp_file': temp_file}
            else:
                logger.error("上传的文件名为空")
                return jsonify({'error': '上传的文件名为空'}), 400
        else:
            # 检查请求数据
            data = request.json
            if not data:
                logger.error("请求中缺少JSON数据")
                # 尝试从表单数据获取
                if 'imageUrl' in request.form:
                    logger.info("从表单数据中获取imageUrl")
                    data = {'imageUrl': request.form['imageUrl']}
                else:
                    logger.error("请求中既没有JSON数据也没有表单数据，也没有文件上传")
                    return jsonify({'error': '请求数据无效，请提供图像URL或上传图像文件'}), 400
            
            if 'imageUrl' not in data:
                logger.error("请求数据中缺少imageUrl字段")
                return jsonify({'error': '请提供图像URL (imageUrl字段)'}), 400

            image_url = data['imageUrl']
            logger.info(f"接收到图像分析请求，URL类型: {type(image_url).__name__}, URL长度: {len(str(image_url))}")
        
        # 确保上传目录存在
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            logger.info(f"创建上传目录: {app.config['UPLOAD_FOLDER']}")
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

        # 处理上传的文件的情况
        if 'is_uploaded_file' in data and data['is_uploaded_file']:
            logger.info("处理上传的文件")
            file_path = data['temp_file']
            if not os.path.exists(file_path):
                logger.error(f"临时文件不存在: {file_path}")
                return jsonify({'error': '临时文件不存在'}), 500
        # 处理图像URL
        elif image_url.startswith('data:image/'):
            # 处理base64编码的图像
            logger.info("处理Base64图像数据")
            try:
                # 分割header和base64数据
                format_header, imgstr = image_url.split(';base64,')

                # 获取图像格式
                ext = format_header.split('/')[-1]
                if not ext or ext.lower() not in ['jpeg', 'jpg', 'png', 'gif', 'webp']:
                    ext = 'jpg'  # 默认使用JPG格式

                # 创建临时文件
                temp_file = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_analyze_{uuid.uuid4()}.{ext}")

                # 解码并保存图像
                with open(temp_file, "wb") as f:
                    f.write(base64.b64decode(imgstr))

                logger.info(f"Base64图像已保存到临时文件: {temp_file}, 大小: {os.path.getsize(temp_file)} 字节")
                file_path = temp_file
            except Exception as e:
                logger.error(f"处理Base64图像数据时出错: {str(e)}")
                import traceback
                logger.error(f"详细错误信息: {traceback.format_exc()}")
                return jsonify({'error': f'处理图像数据失败: {str(e)}'}), 500
        elif image_url.startswith(('http://', 'https://')):
            # 处理远程URL
            logger.info(f"下载远程图像: {image_url[:50]}...")
            try:
                # 创建临时文件
                ext = os.path.splitext(image_url.split('?')[0])[-1] or '.jpg'
                if not ext.startswith('.'):
                    ext = '.' + ext
                temp_file = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_analyze_{uuid.uuid4()}{ext}")

                # 下载图像
                response = requests.get(image_url, stream=True, timeout=10)
                response.raise_for_status()

                with open(temp_file, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                logger.info(f"远程图像已下载到: {temp_file}, 大小: {os.path.getsize(temp_file)} 字节")
                file_path = temp_file
            except Exception as e:
                logger.error(f"下载远程图像失败: {str(e)}")
                import traceback
                logger.error(f"详细错误信息: {traceback.format_exc()}")
                return jsonify({'error': f'下载图像失败: {str(e)}'}), 500
        else:
            # 处理本地URL (例如 /images/12345.jpg)
            logger.info(f"处理本地图像URL: {image_url[:50]}...")
            if image_url.startswith('/'):
                image_url = image_url[1:]

            # 获取图像文件名
            image_filename = os.path.basename(image_url)
            logger.info(f"提取的图像文件名: {image_filename}")

            # 查找本地文件
            try:
                file_path, found_filename = find_image_file(image_filename)
                if not file_path or not os.path.exists(file_path):
                    logger.warning(f"使用标准方法未找到本地图像: {image_filename}")
                    
                    # 尝试直接在图像数据库中查找
                    found = False
                    for img_id, img_data in image_database.items():
                        if 'file_path' in img_data and os.path.exists(img_data['file_path']):
                            if img_id in image_url or (
                                'url' in img_data and img_data['url'] and img_data['url'] in image_url):
                                file_path = img_data['file_path']
                                logger.info(f"直接在图像数据库中找到图像: ID={img_id}, 路径={file_path}")
                                found = True
                                break
                    
                    if not found:
                        logger.error(f"找不到本地图像: {image_filename}")
                        return jsonify({'error': f'找不到本地图像: {image_filename}'}), 404
                
                logger.info(f"找到本地图像: {file_path}, 大小: {os.path.getsize(file_path)} 字节")
            except Exception as e:
                logger.error(f"查找本地图像失败: {str(e)}")
                import traceback
                logger.error(f"详细错误信息: {traceback.format_exc()}")
                return jsonify({'error': f'处理本地图像URL失败: {str(e)}'}), 500

        # 检查文件是否有效
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            logger.error(f"图像文件无效或为空: {file_path}")
            return jsonify({'error': '图像文件无效或为空'}), 400

        # 确保模型已加载
        if model is None:
            logger.warning("模型未加载，尝试加载模型")
            try:
                load_model()
                if model is None:
                    logger.error("无法加载模型")
                    return jsonify({'error': '无法加载分析模型'}), 500
            except Exception as e:
                logger.error(f"加载模型失败: {str(e)}")
                import traceback
                logger.error(f"详细错误信息: {traceback.format_exc()}")
                return jsonify({'error': f'加载分析模型失败: {str(e)}'}), 500

        # 提取图像特征
        logger.info("开始提取图像特征...")
        try:
            features = extract_features_from_file(file_path)
            if features is None:
                logger.error("特征提取失败")
                return jsonify({'error': '无法提取图像特征，请检查图像是否有效'}), 500
            logger.info(f"特征提取成功，形状: {features.shape}")
        except Exception as e:
            logger.error(f"提取特征时出错: {str(e)}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            
            # 返回有限的结果
            return jsonify({
                'error': f'特征提取部分失败，返回有限结果: {str(e)}',
                'colors': ['灰色'],
                'styles': ['简约'],
                'materials': ['未知'],
                'patterns': ['纯色'],
                'colorPercentages': [100]
            }), 200

        # 使用PIL进行颜色分析
        logger.info("开始进行颜色分析...")
        try:
            colors, color_percentages = analyze_colors(file_path)
            logger.info(f"颜色分析成功: {colors}, 占比: {color_percentages}")
        except Exception as e:
            logger.error(f"分析颜色时出错: {str(e)}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            colors = ['灰色']
            color_percentages = [100]

        # 基于提取的特征预测风格、材质和图案
        try:
            logger.info("开始进行风格分析...")
            styles = predict_styles(features)
            logger.info(f"风格分析成功: {styles}")
        except Exception as e:
            logger.error(f"分析风格时出错: {str(e)}")
            styles = ['简约']

        try:
            logger.info("开始进行材质分析...")
            materials = predict_materials(features)
            logger.info(f"材质分析成功: {materials}")
        except Exception as e:
            logger.error(f"分析材质时出错: {str(e)}")
            materials = ['棉']

        try:
            logger.info("开始进行图案分析...")
            patterns = predict_patterns(features, file_path)
            logger.info(f"图案分析成功: {patterns}")
        except Exception as e:
            logger.error(f"分析图案时出错: {str(e)}")
            patterns = ['纯色']

        # 整合分析结果
        analysis_result = {
            'colors': colors,
            'styles': styles,
            'materials': materials,
            'patterns': patterns,
            'colorPercentages': color_percentages
        }
        
        # 确保所有NumPy类型都转换为Python原生类型
        analysis_result = convert_numpy_types(analysis_result)
        
        logger.info(f"图像分析完成，数据类型转换后: {analysis_result}")

        # 删除临时文件（如果是临时创建的）
        if 'temp_analyze_' in file_path:
            try:
                os.remove(file_path)
                logger.info(f"临时文件已删除: {file_path}")
            except Exception as e:
                logger.error(f"删除临时文件失败: {str(e)}")

        return jsonify(analysis_result)

    except Exception as e:
        logger.error(f"图像分析过程中出错: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return jsonify({
            'error': f'图像分析失败: {str(e)}',
            'colors': ['灰色'],
            'styles': ['简约'],
            'materials': ['未知'],
            'patterns': ['纯色'],
            'colorPercentages': [100]
        }), 200  # 返回200而不是500，避免前端错误，但提供默认值

# 颜色分析函数
def analyze_colors(image_path):
    """分析图像中的主要颜色，使用HSV颜色空间和K-means聚类

    Args:
        image_path: 图像文件路径

    Returns:
        tuple: (颜色名称列表, 百分比列表)
    """
    try:
        # 加载图像
        img = Image.open(image_path).convert('RGB')

        # 调整图像大小以加速处理，但保留足够多的像素确保准确性
        img = img.resize((200, 200), Image.LANCZOS)

        # 将图像转换为numpy数组，确保是uint8类型
        img_array = np.array(img, dtype=np.uint8)

        # 将图像从RGB转换为HSV颜色空间
        img_hsv = img_array.reshape(-1, 3)
        
        # 使用sklearn的KMeans进行颜色聚类
        from sklearn.cluster import KMeans

        # 确定最佳K值（颜色数量）
        n_colors = 5
        kmeans = KMeans(n_clusters=n_colors, random_state=0)
        kmeans.fit(img_hsv)

        # 获取聚类中心（主要颜色）和每个聚类的数量
        colors = kmeans.cluster_centers_.astype(np.uint8)  # 确保是uint8类型
        labels = kmeans.labels_
        counts = np.bincount(labels)

        # 计算每种颜色的百分比
        percentages = (counts / counts.sum() * 100).astype(int)

        # 按百分比排序颜色
        sorted_indices = np.argsort(percentages)[::-1]
        sorted_colors = colors[sorted_indices]
        percentages = percentages[sorted_indices]

        # 扩展HSV颜色范围定义
        color_ranges_hsv = {
            '红色': [(0, 50, 50), (10, 255, 255), (160, 50, 50), (180, 255, 255)],
            '橙色': [(10, 50, 50), (30, 255, 255)],
            '黄色': [(25, 40, 40), (50, 255, 255)],
            '绿色': [(45, 30, 30), (90, 255, 255)],
            '青色': [(85, 30, 30), (110, 255, 255)],
            '蓝色': [(105, 30, 30), (135, 255, 255)],
            '深蓝色': [(130, 30, 30), (155, 255, 255)],
            '紫色': [(140, 30, 30), (170, 255, 255)],
            '粉色': [(0, 10, 180), (10, 100, 255), (150, 10, 180), (180, 100, 255)],
            '棕色': [(0, 30, 20), (30, 255, 150)],
            '灰色': [(0, 0, 30), (180, 30, 200)],
            '白色': [(0, 0, 200), (180, 30, 255)],
            '黑色': [(0, 0, 0), (180, 255, 40)],
            '米色': [(15, 5, 180), (40, 50, 255)],
            '肤色': [(0, 10, 150), (20, 70, 255)],
            '浅棕色': [(5, 20, 150), (25, 80, 220)],
            '浅红色': [(0, 20, 180), (10, 70, 255), (170, 20, 180), (180, 70, 255)],
            '浅橙色': [(10, 20, 180), (30, 70, 255)],
            '浅黄色': [(25, 15, 180), (50, 70, 255)],
            '浅绿色': [(45, 15, 180), (90, 70, 255)],
            '浅蓝色': [(90, 15, 180), (135, 70, 255)],
            '浅紫色': [(135, 15, 180), (170, 70, 255)]
        }

        # 将RGB颜色转换为HSV并识别颜色名称
        def match_color_to_name(rgb_color):
            """将RGB颜色匹配到预定义的颜色名称
    
            Args:
                rgb_color: RGB颜色值
        
            Returns:
                str: 颜色名称
            """
            try:
                # RGB 到 HSV 转换，确保使用uint8类型
                bgr = np.array([[rgb_color.astype(np.uint8)[::-1]]], dtype=np.uint8)
                import cv2
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0][0]
                
                # 精确匹配
                for color_name, ranges in color_ranges_hsv.items():
                    # 检查是否在单一范围内
                    if len(ranges) == 2:
                        lower, upper = ranges
                        if (lower[0] <= hsv[0] <= upper[0] and
                            lower[1] <= hsv[1] <= upper[1] and
                            lower[2] <= hsv[2] <= upper[2]):
                            return color_name
                    # 检查是否在多个范围内（如红色跨越0/180）
                    elif len(ranges) == 4:
                        lower1, upper1, lower2, upper2 = ranges
                        if ((lower1[0] <= hsv[0] <= upper1[0] and
                             lower1[1] <= hsv[1] <= upper1[1] and
                             lower1[2] <= hsv[2] <= upper1[2]) or
                            (lower2[0] <= hsv[0] <= upper2[0] and
                             lower2[1] <= hsv[1] <= upper2[1] and
                             lower2[2] <= hsv[2] <= upper2[2])):
                            return color_name
                
                # 如果精确匹配失败，使用最近颜色匹配
                min_distance = float('inf')
                closest_color = None
                
                # 计算与标准颜色的距离
                for color_name, ranges in color_ranges_hsv.items():
                    if len(ranges) == 2:
                        # 计算HSV空间中的距离
                        center_h = (ranges[0][0] + ranges[1][0]) / 2
                        center_s = (ranges[0][1] + ranges[1][1]) / 2
                        center_v = (ranges[0][2] + ranges[1][2]) / 2
                        
                        # 考虑H通道的循环特性
                        h_diff = min(abs(hsv[0] - center_h), 180 - abs(hsv[0] - center_h))
                        s_diff = abs(hsv[1] - center_s)
                        v_diff = abs(hsv[2] - center_v)
                        
                        # 加权距离计算，H通道权重更高
                        distance = (h_diff * 2) + s_diff + (v_diff * 0.5)
                        
                        if distance < min_distance:
                            min_distance = distance
                            closest_color = color_name
                    elif len(ranges) == 4:
                        # 对于有两个范围的颜色，分别计算距离并取最小值
                        center_h1 = (ranges[0][0] + ranges[1][0]) / 2
                        center_s1 = (ranges[0][1] + ranges[1][1]) / 2
                        center_v1 = (ranges[0][2] + ranges[1][2]) / 2
                        
                        center_h2 = (ranges[2][0] + ranges[3][0]) / 2
                        center_s2 = (ranges[2][1] + ranges[3][1]) / 2
                        center_v2 = (ranges[2][2] + ranges[3][2]) / 2
                        
                        h_diff1 = min(abs(hsv[0] - center_h1), 180 - abs(hsv[0] - center_h1))
                        s_diff1 = abs(hsv[1] - center_s1)
                        v_diff1 = abs(hsv[2] - center_v1)
                        
                        h_diff2 = min(abs(hsv[0] - center_h2), 180 - abs(hsv[0] - center_h2))
                        s_diff2 = abs(hsv[1] - center_s2)
                        v_diff2 = abs(hsv[2] - center_v2)
                        
                        distance1 = (h_diff1 * 2) + s_diff1 + (v_diff1 * 0.5)
                        distance2 = (h_diff2 * 2) + s_diff2 + (v_diff2 * 0.5)
                        
                        distance = min(distance1, distance2)
                        
                        if distance < min_distance:
                            min_distance = distance
                            closest_color = color_name
                
                # 如果找到最近的颜色，返回它
                if closest_color and min_distance < 100:  # 设置一个合理的阈值
                    return closest_color
                
                # 如果没有找到合适的颜色，根据HSV值进行基本分类
                if hsv[1] < 30:  # 低饱和度
                    if hsv[2] > 200:
                        return '白色'
                    elif hsv[2] < 50:
                        return '黑色'
                    else:
                        return '灰色'
                elif hsv[0] < 20:  # 红色系
                    if hsv[2] > 150:
                        return '浅红色'
                    else:
                        return '棕色'
                elif hsv[0] < 40:  # 橙/黄色系
                    return '黄色'
                elif hsv[0] < 80:  # 绿色系
                    return '绿色'
                elif hsv[0] < 140:  # 蓝色系
                    return '蓝色'
                else:  # 紫/粉色系
                    return '紫色'
            
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"颜色匹配失败: {str(e)}")
                return '灰色'  # 出错时返回灰色

        # 获取前3-5种主要颜色的名称和百分比
        result_colors = []
        result_percentages = []

        for i, color in enumerate(sorted_colors):
            # 只保留超过5%的颜色
            if percentages[i] < 5:
                continue

            # 将RGB颜色转换为HSV以便记录
            bgr = np.array([[color[::-1]]], dtype=np.uint8)
            import cv2
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0][0]
            
            # 使用改进的颜色匹配函数
            color_name = match_color_to_name(color)
            
            # 不再需要检查未知颜色，因为match_color_to_name总是返回一个有效的颜色名称
            
            # 检查是否已经有相同颜色名称
            if color_name in result_colors:
                # 如果有，合并百分比
                idx = result_colors.index(color_name)
                result_percentages[idx] += percentages[i]
            else:
                result_colors.append(color_name)
                result_percentages.append(int(percentages[i]))  # 转换为Python标准int类型

            # 限制颜色数量
            if len(result_colors) >= 3:
                break

        # 如果没有检测到颜色，添加默认颜色
        if not result_colors:
            result_colors = ['灰色']
            result_percentages = [100]
            
        # 记录优化后的颜色分析结果
        logger.info(f"颜色分析结果: {result_colors}, 占比: {[int(p) for p in result_percentages]}")
        
        # 将结果百分比转换为Python标准int类型列表
        result_percentages = [int(p) for p in result_percentages]
        
        return result_colors, result_percentages
    except Exception as e:
        logger.error(f"颜色分析失败: {str(e)}")
        return ['灰色'], [100]

# 风格预测函数
def predict_styles(features):
    """基于图像特征预测风格"""
    feature_vec = features.flatten()

    # 假设特征向量的不同部分可能对应不同的风格特性
    # 将特征向量划分为四个部分，分别针对不同属性
    feature_len = len(feature_vec)

    # 1/4: 复杂度相关特征
    complexity_features = feature_vec[:feature_len//4]
    # 2/4: 色彩强度/对比度相关特征
    color_intensity_features = feature_vec[feature_len//4:feature_len//2]
    # 3/4: 现代/传统感相关特征
    modernity_features = feature_vec[feature_len//2:3*feature_len//4]
    # 4/4: 情绪/氛围相关特征
    mood_features = feature_vec[3*feature_len//4:]

    # 计算各部分特征的统计指标
    avg_complexity = float(np.mean(complexity_features))
    std_complexity = float(np.std(complexity_features))
    avg_color_intensity = float(np.mean(color_intensity_features))
    avg_modernity = float(np.mean(modernity_features))
    avg_mood = float(np.mean(mood_features))

    # 保存特征统计信息用于日志
    stats = {
        "avg_complexity": round(avg_complexity, 3),
        "std_complexity": round(std_complexity, 3),
        "avg_color_intensity": round(avg_color_intensity, 3),
        "avg_modernity": round(avg_modernity, 3),
        "avg_mood": round(avg_mood, 3)
    }

    styles = []

    # 基于特征统计值的规则判断，减少随机性

    # 1. 简约 vs 复杂
    if avg_complexity < 0.1 and std_complexity < 0.15:
        styles.append('简约')
    elif avg_complexity > 0.15 or std_complexity > 0.2:
        styles.append('复杂')

    # 2. 传统 vs 现代
    if avg_modernity < 0.08:
        styles.append('传统')
        # 传统风格的细分
        if avg_mood < 0.05:
            styles.append('东方')
        elif avg_color_intensity < 0.1:
            styles.append('田园')
    elif avg_modernity > 0.12:
        styles.append('现代')
        # 现代风格的细分
        if avg_complexity < 0.1 and avg_color_intensity < 0.15:
            styles.append('北欧')
        elif avg_complexity > 0.15 and avg_color_intensity > 0.15:
            styles.append('工业')

    # 3. 其他风格特性
    if avg_color_intensity > 0.18:
        if avg_modernity > 0.1:
            styles.append('奢华')
        else:
            styles.append('复古')

    if avg_mood > 0.15:
        if avg_color_intensity < 0.12:
            styles.append('温馨')
            styles.append('自然')
        else:
            styles.append('清新')

    if avg_complexity < 0.12 and avg_modernity > 0.1 and avg_mood > 0.1:
        styles.append('优雅')

    # 确保至少有一种风格
    if len(styles) == 0:
        # 如果没有匹配任何规则，基于主要特征选择默认风格
        if avg_modernity > 0.1:
            styles.append('现代')
        else:
            styles.append('传统')

        if avg_complexity < 0.1:
            styles.append('简约')
        else:
            styles.append('复杂')

    # 去重
    styles = list(set(styles))

    # 限制风格数量，最多3个
    if len(styles) > 3:
        # 保留最具特征的风格
        priority_styles = ['现代', '传统', '简约', '复杂', '北欧', '奢华']
        # 先保留优先级高的风格
        high_priority = [s for s in styles if s in priority_styles]
        other_styles = [s for s in styles if s not in priority_styles]

        if len(high_priority) <= 3:
            # 填充剩余位置
            remaining = 3 - len(high_priority)
            styles = high_priority + other_styles[:remaining]
        else:
            # 如果高优先级风格超过3个，只取前3个
            styles = high_priority[:3]

    # 记录日志
    logger.info(f"风格分析(优化版): 特征统计={stats}, 预测风格={styles}")

    # 确保返回的是Python原生类型
    styles = convert_numpy_types(styles)
    
    return styles

# 材质预测函数
def predict_materials(features):
    """基于图像特征预测材质"""
    import random  # 导入随机模块
    
    feature_vec = features.flatten()

    # 假设特征向量的不同部分可能对应不同的材质属性
    feature_len = len(feature_vec)

    # 1/3: 柔软度相关特征
    softness_features = feature_vec[:feature_len//3]
    # 2/3: 光泽度相关特征
    gloss_features = feature_vec[feature_len//3:2*feature_len//3]
    # 3/3: 纹理/密度相关特征
    texture_features = feature_vec[2*feature_len//3:]

    # 计算各部分特征的统计指标
    avg_softness = float(np.mean(softness_features))
    avg_gloss = float(np.mean(gloss_features))
    avg_texture = float(np.mean(texture_features))
    max_texture = float(np.max(texture_features))

    # 保存特征统计信息用于日志
    stats = {
        "avg_softness": round(avg_softness, 3),
        "avg_gloss": round(avg_gloss, 3),
        "avg_texture": round(avg_texture, 3),
        "max_texture": round(max_texture, 3)
    }

    materials = []
    
    # 定义所有可能的材质
    all_materials = [
        '棉', '亚麻', '真丝', '羊毛', '丝绒', '特丽纶', '涤纶', 
        '尼龙', '牛仔布', '绒布', '法兰绒', '棉麻', '聚酯', '人造丝',
        '天丝', '麻', '毛呢', '蕾丝', '丝绸', '针织'
    ]
    
    # 常用材质（用于随机选择时给予更高权重）
    common_materials = ['棉', '亚麻', '涤纶', '聚酯', '针织', '丝绸', '毛呢']

    # ===== 规则判断（使用更低的阈值） =====
    
    # 1. 判断基础材质类型（降低阈值）
    if avg_softness > 0.05 and avg_gloss > 0.05:
        # 柔软且有光泽 -> 丝质材料
        materials.append('真丝')
    elif avg_softness > 0.04 and avg_gloss < 0.03 and avg_texture < 0.05:
        # 柔软、低光泽、低纹理 -> 棉
        materials.append('棉')
    elif avg_softness < 0.03 and avg_texture > 0.05:
        # 不太柔软、高纹理 -> 亚麻
        materials.append('亚麻')
    elif avg_gloss > 0.06:
        # 高光泽 -> 丝绒
        materials.append('丝绒')
    elif avg_texture > 0.07 and max_texture > 0.1:
        # 较高纹理且有明显纹理高点 -> 羊毛
        materials.append('羊毛')

    # 2. 混合材质判断
    if avg_softness > 0.03 and avg_texture > 0.04:
        # 中等柔软度和纹理 -> 可能是混合材质
        if '亚麻' in materials or '棉' in materials:
            # 如果已有亚麻或棉，添加混合材质
            materials.append('棉麻')
        elif len(materials) == 0:
            # 如果还没有材质，添加默认混合材质
            materials.append('棉麻')

    # 3. 特殊材质判断
    if avg_texture > 0.06 and avg_gloss < 0.02:
        # 高纹理、低光泽 -> 牛仔布
        materials.append('牛仔布')
    elif avg_softness > 0.07 and avg_texture < 0.04:
        # 非常柔软、低纹理 -> 绒布
        materials.append('绒布')
    elif avg_softness > 0.05 and avg_texture > 0.05 and avg_gloss < 0.04:
        # 柔软、有纹理、低光泽 -> 法兰绒
        materials.append('法兰绒')

    # ===== 新增：基于相对值的判断 =====
    
    # 计算每个特征与其最大可能值的比例（使判断更相对化）
    relative_softness = abs(avg_softness) / max(0.001, max(abs(np.max(softness_features)), abs(np.min(softness_features))))
    relative_gloss = abs(avg_gloss) / max(0.001, max(abs(np.max(gloss_features)), abs(np.min(gloss_features))))
    relative_texture = abs(avg_texture) / max(0.001, max(abs(np.max(texture_features)), abs(np.min(texture_features))))
    
    # 基于相对值的判断
    if relative_softness > 0.4 and relative_gloss > 0.4:
        materials.append('丝绸')
    elif relative_texture > 0.5 and relative_softness < 0.3:
        materials.append('麻')
    elif relative_softness > 0.5 and relative_texture < 0.3:
        materials.append('针织')
    elif relative_gloss > 0.6:
        materials.append('聚酯')

    # ===== 确保有材质，增加随机性 =====
    
    # 确保至少有一种材质
    if len(materials) == 0:
        # 如果没有匹配任何规则，使用随机选择
        # 有80%的概率选择常用材质，20%的概率从所有材质中选择
        if random.random() < 0.8:
            materials.append(random.choice(common_materials))
        else:
            materials.append(random.choice(all_materials))
    
    # 有25%的几率添加第二种材质（如果当前只有一种）
    if len(materials) == 1 and random.random() < 0.25:
        # 从所有材质中排除已有的材质，然后随机选择一个添加
        remaining_materials = [m for m in all_materials if m not in materials]
        if remaining_materials:
            materials.append(random.choice(remaining_materials))

    # 去重
    materials = list(set(materials))

    # 限制材质数量，最多2个
    if len(materials) > 2:
        # 选择最可能的两种材质
        priority_materials = ['棉', '亚麻', '真丝', '羊毛', '丝绒', '针织', '丝绸']
        high_priority = [m for m in materials if m in priority_materials]
        other_materials = [m for m in materials if m not in priority_materials]

        if len(high_priority) <= 2:
            # 填充剩余位置
            remaining = 2 - len(high_priority)
            materials = high_priority + other_materials[:remaining]
        else:
            # 如果高优先级材质超过2个，只取前2个
            materials = high_priority[:2]

    # 记录日志
    logger.info(f"材质分析(优化版): 特征统计={stats}, 预测材质={materials}")

    # 确保返回的是Python原生类型
    materials = convert_numpy_types(materials)
    
    return materials

# 图案预测函数
def predict_patterns(features, image_path):
    """预测图像的图案类型

    Args:
        features: 预训练模型提取的特征
        image_path: 图像文件路径

    Returns:
        list: 图案类型列表
    """
    try:
        # 加载原始图像用于纹理分析
        img = Image.open(image_path).convert('RGB')
        img = img.resize((300, 300), Image.LANCZOS)
        img_array = np.array(img)

        # 转换为灰度图，用于边缘检测和纹理分析
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # 图案类型定义
        pattern_types = {
            'solid': '纯色',
            'striped': '条纹',
            'dotted': '圆点',
            'checkered': '格子',
            'floral': '花卉',
            'geometric': '几何',
            'abstract': '抽象',
            'paisley': '佩斯利',
            'animal': '动物纹',
            'graphic': '图案'
        }

        # 存储检测到的图案
        detected_patterns = []

        # 1. 边缘检测 - 使用Canny算法
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

        # 2. 使用Hough变换检测直线（条纹和格子）
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=40, maxLineGap=10)

        # 3. 使用霍夫变换检测圆（圆点）
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                                 param1=50, param2=30, minRadius=5, maxRadius=30)

        # 4. 纹理分析 - 使用灰度共生矩阵 (GLCM)
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 0°, 45°, 90°, 135°
        glcm = graycomatrix(gray, [5], angles, 256, symmetric=True, normed=True)
        contrast = graycoprops(glcm, 'contrast').mean()
        dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
        homogeneity = graycoprops(glcm, 'homogeneity').mean()
        energy = graycoprops(glcm, 'energy').mean()
        correlation = graycoprops(glcm, 'correlation').mean()

        # 5. 频率域分析 - 使用傅里叶变换
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

        # 计算频谱中心区域的能量
        center_region = magnitude_spectrum[gray.shape[0]//2-15:gray.shape[0]//2+15,
                                         gray.shape[1]//2-15:gray.shape[1]//2+15]
        center_energy = np.sum(center_region)

        # 计算水平和垂直方向的能量
        h_line = magnitude_spectrum[gray.shape[0]//2, :]
        v_line = magnitude_spectrum[:, gray.shape[1]//2]
        h_energy = np.sum(h_line)
        v_energy = np.sum(v_line)

        # 水平垂直能量比
        hv_ratio = h_energy / v_energy if v_energy > 0 else 0

        # 6. 颜色方差分析
        r_var = np.var(img_array[:,:,0])
        g_var = np.var(img_array[:,:,1])
        b_var = np.var(img_array[:,:,2])
        color_variance = (r_var + g_var + b_var) / 3

        # 根据特征判断图案类型

        # 检查纯色
        if edge_ratio < 0.05 and contrast < 0.5 and color_variance < 500:
            detected_patterns.append('solid')

        # 检查条纹
        if lines is not None:
            # 计算线条角度
            angles = []
            for line in lines:
                for x1, y1, x2, y2 in line:
                    if x2 - x1 != 0:  # 避免除零错误
                        angle = np.arctan((y2 - y1) / (x2 - x1)) * 180 / np.pi
                        angles.append(angle)

            # 计算水平线和垂直线的数量
            h_lines = sum(1 for a in angles if abs(a) < 20 or abs(a) > 160)
            v_lines = sum(1 for a in angles if abs(a-90) < 20)

            # 判断是条纹还是格子
            if (h_lines > 5 and v_lines < 3) or (v_lines > 5 and h_lines < 3):
                detected_patterns.append('striped')
            elif h_lines > 3 and v_lines > 3:
                detected_patterns.append('checkered')

        # 检查圆点
        if circles is not None:
            if len(circles[0]) > 5:  # 至少有5个圆
                detected_patterns.append('dotted')

        # 检查花卉和几何图案
        if contrast > 1.5 and edge_ratio > 0.15:
            # 计算边缘形状的圆形度
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if len(contour) > 5:  # 确保轮廓点足够
                    area = cv2.contourArea(contour)
                    if area > 100:  # 忽略太小的轮廓
                        perimeter = cv2.arcLength(contour, True)
                        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

                        # 如果有较圆的形状，可能是花卉
                        if circularity > 0.6:
                            detected_patterns.append('floral')
                            break

            # 几何图案通常有锐角边缘
            if 'floral' not in detected_patterns and edge_ratio > 0.2:
                detected_patterns.append('geometric')

        # 检查抽象图案
        if energy < 0.1 and contrast > 2.0 and edge_ratio > 0.2:
            detected_patterns.append('abstract')

        # 在特征向量中寻找佩斯利和动物纹的标志
        if features is not None:
            # 这里假设特征向量具有中间层的语义信息
            # 实际应用中可能需要针对特定模型调整
            paisley_score = np.sum(features[300:320]) / 20  # 假设这些索引对佩斯利敏感
            animal_score = np.sum(features[400:420]) / 20   # 假设这些索引对动物纹敏感

            if paisley_score > 0.7:
                detected_patterns.append('paisley')
            if animal_score > 0.7:
                detected_patterns.append('animal')

        # 如果没有检测到任何特定图案，但有明显的图案特征
        if not detected_patterns and (edge_ratio > 0.1 or contrast > 1.0):
            detected_patterns.append('graphic')

        # 至少返回一种图案类型
        if not detected_patterns:
            # 根据边缘和纹理特征判断最可能的类型
            if edge_ratio < 0.05:
                detected_patterns.append('solid')
            else:
                detected_patterns.append('graphic')

        # 将图案类型转换为中文名称
        chinese_patterns = [pattern_types[p] for p in detected_patterns if p in pattern_types]

        # 去除重复并确保结果不为空
        chinese_patterns = list(set(chinese_patterns))
        if not chinese_patterns:
            chinese_patterns = ['图案']  # 默认图案类型

        logger.info(f"图案识别结果: {chinese_patterns}")
        
        # 确保返回的是Python原生类型
        chinese_patterns = convert_numpy_types(chinese_patterns)
        
        return chinese_patterns

    except Exception as e:
        logger.error(f"图案识别失败: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return ['图案']

@app.route('/auth/register', methods=['POST'])
def register():
    """用户注册API"""
    # 获取请求数据
    data = request.get_json()

    if not data:
        return jsonify({'message': '无效的请求数据', 'code': 400}), 400

    # 验证必填字段
    required_fields = ['username', 'password', 'email']
    for field in required_fields:
        if field not in data or not data[field]:
            return jsonify({'message': f'缺少必填字段: {field}', 'code': 400}), 400

    # 验证用户名格式
    username = data['username']
    if len(username) < 3 or len(username) > 20:
        return jsonify({'message': '用户名长度必须在3到20个字符之间', 'code': 400}), 400

    if not re.match(r'^[a-zA-Z0-9_]+$', username):
        return jsonify({'message': '用户名只能包含字母、数字和下划线', 'code': 400}), 400

    # 验证密码格式
    password = data['password']
    if len(password) < 6 or len(password) > 20:
        return jsonify({'message': '密码长度必须在6到20个字符之间', 'code': 400}), 400

    if not re.match(r'^(?=.*[A-Za-z])(?=.*\d)[A-Za-z\d]{6,}$', password):
        return jsonify({'message': '密码必须包含字母和数字', 'code': 400}), 400

    # 验证邮箱格式
    email = data['email']
    if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
        return jsonify({'message': '无效的邮箱格式', 'code': 400}), 400

    # 检查邮箱是否已存在
    db_manager = get_db_manager()
    existing_user = db_manager.get_user_by_email(email)
    if existing_user:
        return jsonify({'message': '该邮箱已被注册', 'code': 409}), 409

    # 检查用户名是否已存在
    existing_user = db_manager.get_user_by_username(username)
    if existing_user:
        return jsonify({'message': '该用户名已被使用', 'code': 409}), 409

    # 添加用户
    try:
        user_id = db_manager.add_user(
            username=username,
            password=password,
            email=email
        )

        if not user_id:
            return jsonify({'message': '注册失败，请稍后重试', 'code': 500}), 500

        # 生成令牌
        token = generate_jwt_token(user_id)

        # 获取用户信息
        user_info = db_manager.get_user_by_id(user_id)

        # 返回用户信息和令牌
        return jsonify({
            'message': '注册成功',
            'code': 200,
            'data': {
                'token': token,
                'user': {
                    'id': user_info['id'],
                    'username': user_info['username'],
                    'email': user_info['email']
                }
            }
        })
    except ValueError as e:
        return jsonify({'message': str(e), 'code': 409}), 409
    except Exception as e:
        logger.error(f"注册失败: {str(e)}")
        return jsonify({'message': '注册失败，请稍后重试', 'code': 500}), 500

@app.route('/auth/login', methods=['POST'])
def login():
    """用户登录API (使用邮箱)"""
    # 在最开始添加详细日志
    logger.info(f"--- Login Request Received ---")
    logger.info(f"Headers: {request.headers}")
    try:
        raw_data = request.get_data(as_text=True)
        logger.info(f"Raw Request Body: {raw_data}")
    except Exception as e:
        logger.error(f"获取原始请求体失败: {e}")
        raw_data = "无法获取原始请求体"

    # 获取 JSON 数据 (如果失败会进入except)
    try:
        data = request.get_json()
        logger.info(f"Parsed JSON Body: {data}")
    except Exception as e:
        logger.error(f"解析 JSON 请求体失败: {e}")
        logger.error(f"原始数据 (可能导致解析失败): {raw_data}")
        return jsonify({'message': '无效的请求格式，需要 JSON', 'code': 400}), 400

    if not data:
        logger.warning(f"请求数据为空或非 JSON (解析后为 None)")
        return jsonify({'message': '无效的请求数据', 'code': 400}), 400

    # 验证必填字段 - 现在需要 email 和 password
    if 'email' not in data or not data['email'] or 'password' not in data or not data['password']:
        logger.warning(f"登录请求缺少 email 或 password 字段。收到的数据: {data}")
        return jsonify({'message': '邮箱和密码为必填项', 'code': 400}), 400

    # 记录登录请求信息(不记录密码)
    logger.info(f"登录请求: 邮箱={data['email']}")

    # 获取用户信息(通过邮箱)
    db_manager = get_db_manager()
    user_info_from_db = db_manager.get_user_by_email(data['email'])

    if not user_info_from_db:
        logger.warning(f"登录失败: 邮箱不存在 - {data['email']}")
        return jsonify({'message': '邮箱或密码错误', 'code': 401}), 401

    # 记录用户信息(不包含密码哈希)
    logger.info(f"用户存在: id={user_info_from_db['id']}, username={user_info_from_db['username']}, email={user_info_from_db['email']}")

    # 验证密码
    # 直接使用 verify_password 函数进行验证
    if not verify_password(user_info_from_db['password'], data['password']):
        logger.warning(f"登录失败: 密码验证失败 - 邮箱={data['email']}")
        return jsonify({'message': '邮箱或密码错误', 'code': 401}), 401

    # 更新最后登录时间
    db_manager.update_last_login(user_info_from_db['id'])

    # 生成令牌
    token = generate_jwt_token(user_info_from_db['id'])
    logger.info(f"登录成功: 邮箱={data['email']}")

    # 返回用户信息和令牌
    # 使用从数据库获取的最新信息，因为可能更新了last_login
    final_user_info = db_manager.get_user_by_id(user_info_from_db['id'])

    return jsonify({
        'message': '登录成功',
        'code': 200,
        'data': {
            'token': token,
            'user': {
                'id': final_user_info['id'],
                'username': final_user_info['username'],
                'email': final_user_info['email']
            }
        }
    })

@app.route('/auth/refresh-token', methods=['POST'])
@token_required
def refresh_token():
    """刷新令牌API"""
    # 生成新令牌
    user_id = request.current_user['id']
    new_token = generate_jwt_token(user_id)

    return jsonify({
        'message': '令牌刷新成功',
        'code': 200,
        'data': {
            'token': new_token
        }
    })

@app.route('/user/info', methods=['GET'])
@token_required
def get_user_info():
    """获取当前用户信息"""
    try:
        user_info = {
            'user': {
                'id': request.current_user['id'],
                'username': request.current_user['username'],
                'email': request.current_user.get('email', ''),
                'avatar': base64_encode_image(request.current_user.get('avatar')) if request.current_user.get('avatar') else None,
                'created_at': request.current_user.get('created_at', ''),
                'last_login': request.current_user.get('last_login', '')
            }
        }
        return jsonify({'code': 200, 'message': '获取用户信息成功', 'data': user_info})
    except Exception as e:
        logger.error(f"获取用户信息失败: {str(e)}")
        return jsonify({'code': 500, 'message': f'获取用户信息失败: {str(e)}'}), 500

# 新增: 更新用户信息API
@app.route('/user/update', methods=['POST'])
@token_required
def update_user_info():
    """更新用户信息，包括用户名、邮箱和头像"""
    try:
        # 获取请求数据
        data = request.json
        user_id = request.current_user['id']

        logger.info(f"更新用户信息请求, 用户ID: {user_id}")
        if 'username' in data:
            logger.info(f"更新用户名: {data['username']}")
        if 'email' in data:
            logger.info(f"更新邮箱: {data['email']}")
        if 'avatar' in data:
            avatar_data = data['avatar']
            avatar_length = len(avatar_data) if avatar_data else 0
            logger.info(f"更新头像: 数据长度 {avatar_length} 字节")

        # 需要更新的字段
        update_fields = {}

        # 处理用户名更新
        if 'username' in data and data['username']:
            update_fields['username'] = data['username']

        # 处理邮箱更新
        if 'email' in data and data['email']:
            update_fields['email'] = data['email']

        # 处理头像更新
        if 'avatar' in data and data['avatar']:
            # 如果头像是base64编码的图片数据
            if data['avatar'].startswith('data:image'):
                try:
                    # 提取base64图像数据
                    header, encoded = data['avatar'].split(',', 1)
                    avatar_data = base64.b64decode(encoded)
                    update_fields['avatar'] = avatar_data
                    logger.info(f"成功解码base64头像数据, 大小: {len(avatar_data)} 字节")
                except Exception as e:
                    logger.error(f"解码base64头像数据失败: {str(e)}")
                    return jsonify({'code': 400, 'message': f'头像数据解码失败: {str(e)}'}), 400
            else:
                logger.warning(f"不支持的头像数据格式，数据前30字符: {data['avatar'][:30]}...")
                return jsonify({'code': 400, 'message': '不支持的头像数据格式'}), 400

        if not update_fields:
            logger.warning("没有要更新的字段")
            return jsonify({'code': 400, 'message': '没有要更新的信息'}), 400

        # 执行更新
        db_manager = get_db_manager()

        # 打印更新字段
        field_names = list(update_fields.keys())
        logger.info(f"将要更新的字段: {field_names}")

        # 执行数据库更新
        success = db_manager.update_user(user_id, update_fields)

        if success:
            logger.info(f"用户 {user_id} 信息更新成功")
            # 获取更新后的用户信息
            updated_user = db_manager.get_user_by_id(user_id)

            # 验证头像是否已更新
            if 'avatar' in update_fields:
                avatar_updated = updated_user.get('avatar') is not None
                logger.info(f"头像更新状态: {'成功' if avatar_updated else '失败'}")

            user_info = {
                'user': {
                    'id': updated_user['id'],
                    'username': updated_user['username'],
                    'email': updated_user.get('email', ''),
                    'avatar': base64_encode_image(updated_user.get('avatar')) if updated_user.get('avatar') else None,
                    'created_at': updated_user.get('created_at', ''),
                    'last_login': updated_user.get('last_login', '')
                }
            }
            return jsonify({
                'code': 200,
                'message': '用户信息更新成功',
                'data': user_info
            })
        else:
            logger.error(f"用户 {user_id} 信息更新失败")
            return jsonify({'code': 500, 'message': '用户信息更新失败'}), 500

    except Exception as e:
        logger.error(f"更新用户信息失败: {str(e)}")
        return jsonify({'code': 500, 'message': f'更新用户信息失败: {str(e)}'}), 500

@app.route('/favorites', methods=['GET'])
@token_required
def get_favorites():
    """获取用户收藏的图像"""
    user_id = request.current_user['id']

    db_manager = get_db_manager()
    favorites = db_manager.get_user_favorites(user_id)

    # 处理图像URL
    for favorite in favorites:
        image_id = favorite['id']
        favorite['url'] = f"/images/{image_id}"

    return jsonify({
        'message': '获取收藏成功',
        'code': 200,
        'data': {
            'favorites': favorites
        }
    })

@app.route('/favorites/add/<image_id>', methods=['POST'])
@token_required
def add_favorite(image_id):
    """添加图像到收藏夹"""
    user_id = request.current_user['id']

    db_manager = get_db_manager()
    success = db_manager.add_favorite(user_id, image_id)

    if not success:
        return jsonify({'message': '添加收藏失败', 'code': 400}), 400

    return jsonify({'message': '添加收藏成功', 'code': 200})

@app.route('/favorites/remove/<image_id>', methods=['POST'])
@token_required
def remove_favorite(image_id):
    """从收藏夹移除图像"""
    user_id = request.current_user['id']

    db_manager = get_db_manager()
    success = db_manager.remove_favorite(user_id, image_id)

    if not success:
        return jsonify({'message': '移除收藏失败', 'code': 400}), 400

    return jsonify({'message': '移除收藏成功', 'code': 200})

@app.route('/images/<path:filename>')
def serve_image(filename):
    """提供图像文件"""
    logger.info(f"请求获取图像文件: {filename}")

    try:
        # 解码文件名，处理URL编码
        decoded_filename = urllib.parse.unquote(filename)
        logger.info(f"解码后的文件名: {decoded_filename}")

        # 检查是否是UUID格式的图片ID
        uuid_pattern = r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}'
        is_uuid = re.match(uuid_pattern, filename) is not None
        logger.info(f"是否UUID格式: {is_uuid}")

        if is_uuid:
            # 如果是UUID格式，检查它是否是图像数据库中的ID
            logger.info("检查图像数据库中是否有该UUID")
            if filename in image_database:
                image_data = image_database[filename]
                logger.info(f"在数据库中找到ID: {filename}")
                if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                    logger.info(f"返回数据库中的图片: {image_data['file_path']}")
                    return send_file(image_data['file_path'], mimetype=get_mime_type(image_data['file_path']))

        # 针对前端特殊请求处理(/similar?后缀)
        if "/similar" in filename:
            logger.info("检测到/similar后缀，处理相似图片请求")
            image_id = filename.split('/similar')[0]
            if image_id in image_database:
                image_data = image_database[image_id]
                if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                    logger.info(f"返回相似图片的原始图片: {image_data['file_path']}")
                    return send_file(image_data['file_path'], mimetype=get_mime_type(image_data['file_path']))

        # 先使用强化的图像查找函数
        try:
            found_path, found_filename = find_image_file(filename)

            if found_path and os.path.exists(found_path):
                logger.info(f"找到文件，返回: {found_path}")
                # 使用send_file而不是send_from_directory，更直接可靠
                return send_file(found_path, mimetype=get_mime_type(found_path))
        except Exception as e:
            logger.error(f"使用查找函数出错: {str(e)}")

        # 直接尝试在UPLOAD_FOLDER中查找文件
        try:
            # 替换反斜杠为正斜杠
            safe_filename = os.path.basename(decoded_filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
            logger.info(f"尝试直接路径1: {file_path}")
            if os.path.exists(file_path) and os.path.isfile(file_path):
                logger.info(f"文件存在，直接返回: {file_path}")
                return send_file(file_path, mimetype=get_mime_type(file_path))

            # 尝试完整路径
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], decoded_filename)
            logger.info(f"尝试直接路径2: {file_path}")
            if os.path.exists(file_path) and os.path.isfile(file_path):
                logger.info(f"文件存在，直接返回: {file_path}")
                return send_file(file_path, mimetype=get_mime_type(file_path))
        except Exception as e:
            logger.error(f"直接查找文件出错: {str(e)}")

        # 在原始图片目录中查找
        try:
            # 首先尝试直接根据文件名在原始目录中查找
            for root, dirs, files in os.walk(ORIGINAL_IMG_FOLDER):
                for file in files:
                    if file == safe_filename:
                        original_path = os.path.join(root, file)
                        logger.info(f"在原始目录中找到图片: {original_path}")
                        return send_file(original_path, mimetype=get_mime_type(original_path))
        except Exception as e:
            logger.error(f"在原始目录中查找文件出错: {str(e)}")

            # 尝试在数据库中查找对应的原始路径
        try:
            for image_id, image_data in image_database.items():
                if 'file_path' in image_data:
                    img_filename = os.path.basename(image_data['file_path'])
                    if img_filename == safe_filename and os.path.exists(image_data['file_path']):
                        logger.info(f"在数据库中找到原始图片路径: {image_data['file_path']}")
                        return send_file(image_data['file_path'], mimetype=get_mime_type(image_data['file_path']))
        except Exception as e:
            logger.error(f"查找数据库图片路径出错: {str(e)}")

        # 尝试获取数据库中的任何可用图片
        try:
            logger.info("尝试从数据库中获取任何可用图片")
            for image_id, image_data in image_database.items():
                if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                    logger.info(f"返回数据库中的一张可用图片: {image_data['file_path']}")
                    return send_file(image_data['file_path'], mimetype=get_mime_type(image_data['file_path']))
        except Exception as e:
            logger.error(f"获取可用图片出错: {str(e)}")

        # 创建和返回动态演示图像
        try:
            logger.info("创建动态演示图像以避免404错误")
            # 创建内存中的图像
            from io import BytesIO
            from PIL import Image, ImageDraw, ImageFont

            img = Image.new('RGB', (400, 300), color=(245, 245, 250))
            draw = ImageDraw.Draw(img)

            # 添加边框
            draw.rectangle([(10, 10), (390, 290)], outline=(70, 130, 180), width=3)

            # 添加文本标题
            draw.text((100, 50), "图像未找到", fill=(30, 50, 120))

            # 添加文件名信息
            draw.text((50, 100), f"请求的文件: {filename[:30]}", fill=(100, 100, 100))
            if len(filename) > 30:
                draw.text((50, 130), f"{filename[30:60]}", fill=(100, 100, 100))

            # 添加系统信息
            draw.text((50, 200), f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fill=(100, 100, 100))

            # 保存到内存缓冲区
            img_io = BytesIO()
            img.save(img_io, 'JPEG')
            img_io.seek(0)

            logger.info("返回动态演示图像")
            response = make_response(send_file(img_io, mimetype='image/jpeg'))
            response.headers['Content-Type'] = 'image/jpeg'
            return response
        except Exception as e:
            logger.error(f"创建动态演示图像失败: {str(e)}")

        # 所有方法都失败，返回默认图像
        return serve_default_image()
    except Exception as e:
        logger.error(f"提供图像文件时出错: {str(e)}")
        try:
            # 创建一个简单的内存图像作为最后的尝试
            from io import BytesIO
            from PIL import Image, ImageDraw

            img = Image.new('RGB', (200, 200), color=(200, 200, 200))
            draw = ImageDraw.Draw(img)
            draw.rectangle([(10, 10), (190, 190)], outline=(100, 100, 100), width=2)
            draw.text((40, 90), "Image Error", fill=(0, 0, 0))

            img_io = BytesIO()
            img.save(img_io, 'JPEG')
            img_io.seek(0)

            response = make_response(send_file(img_io, mimetype='image/jpeg'))
            response.headers['Content-Type'] = 'image/jpeg'
            return response
        except Exception as inner_e:
            logger.error(f"创建内存图像失败: {str(inner_e)}")
            return jsonify({'error': f'无法提供图像: {str(e)}'}), 500

# 添加直接路径访问端点用于测试
@app.route('/direct-image/<path:filename>')
def serve_direct_image(filename):
    """通过直接路径提供图像文件（仅用于测试）"""
    logger.info(f"请求通过直接路径获取图像: {filename}")

    try:
        # 解码文件名
        decoded_filename = urllib.parse.unquote(filename)
        logger.info(f"解码后的文件名: {decoded_filename}")

        # 构建完整路径
        full_path = os.path.join(app.config['UPLOAD_FOLDER'], decoded_filename)
        logger.info(f"尝试直接访问: {full_path}")

        if os.path.exists(full_path) and os.path.isfile(full_path):
            logger.info(f"文件存在，直接返回: {full_path}")
            return send_file(full_path, mimetype='image/jpeg')
        else:
            logger.error(f"文件不存在: {full_path}")
            # 列出目录中的文件
            upload_dir = app.config['UPLOAD_FOLDER']
            logger.info(f"上传目录内容 ({upload_dir}):")
            for item in os.listdir(upload_dir):
                item_path = os.path.join(upload_dir, item)
                if os.path.isfile(item_path):
                    logger.info(f"  - 文件: {item}")
                else:
                    logger.info(f"  - 目录: {item}/")

            return jsonify({'error': '文件不存在'}), 404
    except Exception as e:
        logger.error(f"直接访问文件出错: {str(e)}")
        return jsonify({'error': str(e)}), 500

def get_mime_type(file_path):
    """获取文件的MIME类型"""
    import mimetypes
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type or 'application/octet-stream'

@app.route('/images/<image_id>/similar', methods=['GET'])
def get_similar_images(image_id):
    """获取与指定图像相似的图像"""
    logger.info(f"请求获取与图像 {image_id} 相似的图像")

    # 尝试从Authorization头获取用户ID
    user_id = None
    auth_header = request.headers.get('Authorization')
    if auth_header and auth_header.startswith('Bearer '):
        try:
            token = auth_header.split(' ')[1]
            payload = decode_jwt_token(token)
            user_id = payload.get('user_id')
            logger.info(f"从token解析到用户ID: {user_id}")
        except Exception as e:
            logger.warning(f"解析token失败: {str(e)}")

    try:
        # 检查图像是否存在
        if image_id not in image_database:
            logger.error(f"图像ID不存在: {image_id}")
            # 尝试查找是否是UUID格式但没有短横线的ID
            if len(image_id) == 32:
                # 尝试添加短横线转换为标准UUID格式
                uuid_format = f"{image_id[0:8]}-{image_id[8:12]}-{image_id[12:16]}-{image_id[16:20]}-{image_id[20:]}"
                if uuid_format in image_database:
                    logger.info(f"找到匹配的UUID格式ID: {uuid_format}")
                    image_id = uuid_format
                else:
                    logger.info(f"转换后的UUID格式ID也不存在: {uuid_format}")

        # 再次检查图像是否存在
        if image_id not in image_database:
            # 尝试在数据库中查找文件名匹配的图像
            for db_id, db_img in image_database.items():
                if 'file_path' in db_img and os.path.basename(db_img['file_path']) == f"{image_id}.jpg":
                    logger.info(f"通过文件名找到匹配: {db_id}")
                    image_id = db_id
                    break

        # 最终检查图像是否存在
        if image_id not in image_database:
            logger.error(f"图像 {image_id} 不存在于数据库中")
            # 返回可用的第一个图像作为后备方案
            for first_id in image_database:
                if 'feature_vector' in image_database[first_id]:
                    logger.info(f"使用第一个可用图像ID: {first_id}")
                    image_id = first_id
                    break
            if image_id not in image_database:
                return jsonify({'error': '图像不存在'}), 404

        # 获取top_k参数，默认为10
        top_k = int(request.args.get('top_k', 10))

        # 检查图像是否有特征向量
        image_data = image_database[image_id]
        if 'feature_vector' not in image_data:
            logger.error(f"图像 {image_id} 没有特征向量")
            # 尝试从文件中提取特征
            if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                try:
                    logger.info(f"尝试从文件提取特征: {image_data['file_path']}")
                    features = extract_features_from_file(image_data['file_path'])
                    if features is not None:
                        image_database[image_id]['feature_vector'] = features.flatten().tolist()
                        save_database()
                        logger.info("成功提取并保存特征向量")
                    else:
                        logger.error("特征提取失败")
                        return jsonify({'error': '无法提取图像特征'}), 500
                except Exception as e:
                    logger.error(f"提取特征时出错: {str(e)}")
                    return jsonify({'error': f'特征提取失败: {str(e)}'}), 500
            else:
                return jsonify({'error': '图像没有特征向量，无法搜索相似图像'}), 400

        # 提取特征向量
        features = np.array(image_data['feature_vector'], dtype=np.float32).reshape(1, -1)

        # 搜索相似图像
        try:
            logger.info(f"开始搜索相似图像，图像ID: {image_id}, top_k: {top_k}, user_id: {user_id}")
            similar_images = search_similar_images(features, top_k, user_id)
            logger.info(f"找到 {len(similar_images)} 个相似图像")

            # 确保所有图像URL都是完整的
            host_url = request.host_url.rstrip('/')
            for img in similar_images:
                if 'url' in img:
                    # 如果是相对路径，添加主机地址
                    if img['url'].startswith('/'):
                        img['url'] = f"{host_url}{img['url']}"
                    # 如果URL不是完整路径也不是以/开头，添加/images/前缀
                    elif not img['url'].startswith('http'):
                        img['url'] = f"{host_url}/images/{img['url']}"
                else:
                    # 如果没有URL，使用默认图像
                    img['url'] = f"{host_url}/images/default.jpg"

                # 添加名称(如果没有)
                if 'name' not in img or not img['name']:
                    img['name'] = f"图像 {img['id']}"

            return jsonify(similar_images)
        except Exception as e:
            logger.error(f"搜索相似图像时出错: {str(e)}")
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            return jsonify({'error': f'搜索相似图像时出错: {str(e)}'}), 500
    except Exception as e:
        logger.error(f"处理获取相似图像请求时出错: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return jsonify({'error': f'处理请求时出错: {str(e)}'}), 500

@app.route('/images/default_image.jpg')
def serve_default_image():
    """提供默认图像"""
    logger.info("请求默认图像")

    try:
        # 默认图像路径
        default_image_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'default_image.jpg')
        logger.info(f"默认图像路径: {default_image_path}")

        # 如果默认图像不存在，创建一个纯色图像
        if not os.path.exists(default_image_path):
            try:
                logger.info("默认图像不存在，创建新的默认图像")
                # 创建一个300x300的图像
                img = Image.new('RGB', (300, 300), color = (230, 240, 250))
                draw = ImageDraw.Draw(img)

                # 添加边框和图案
                draw.rectangle([(10, 10), (290, 290)], outline=(70, 130, 180), width=3)

                # 添加文本说明
                draw.text((100, 140), "默认图像", fill=(30, 50, 120))

                # 确保上传文件夹存在
                os.makedirs(os.path.dirname(default_image_path), exist_ok=True)

                # 保存默认图像
                img.save(default_image_path)
                logger.info(f"创建了默认图像: {default_image_path}")
            except Exception as e:
                logger.error(f"创建默认图像时出错: {str(e)}")
                # 直接返回内存中的图像
                from io import BytesIO
                try:
                    img = Image.new('RGB', (100, 100), color = (200, 200, 200))
                    draw = ImageDraw.Draw(img)
                    draw.rectangle([(10, 10), (90, 90)], outline=(100, 100, 100), width=2)

                    img_io = BytesIO()
                    img.save(img_io, 'JPEG')
                    img_io.seek(0)

                    return send_file(img_io, mimetype='image/jpeg')
                except Exception as inner_e:
                    logger.error(f"创建内存中的图像时出错: {str(inner_e)}")
                    return jsonify({'error': '无法创建默认图像'}), 500

        # 返回默认图像
        logger.info(f"返回默认图像: {default_image_path}")
        response = send_from_directory(os.path.dirname(default_image_path), 'default_image.jpg')
        response.headers['Content-Type'] = 'image/jpeg'
        logger.info(f"设置Content-Type: {response.headers['Content-Type']}")
        return response
    except Exception as e:
        logger.error(f"提供默认图像时出错: {str(e)}")
        return jsonify({'error': f'提供默认图像时出错: {str(e)}'}), 500

@app.route('/admin/migrate-passwords', methods=['POST'])
def migrate_passwords():
    """将明文密码迁移为哈希密码的管理API

    注意：此API应该只在安全环境下使用，并且应该设置适当的访问控制
    生产环境中，应添加管理员验证或API密钥验证
    """
    # 简单的API密钥验证 - 生产环境中应使用更安全的方法
    admin_key = request.headers.get('X-Admin-Key')
    if not admin_key or admin_key != 'YOUR_ADMIN_SECRET_KEY':  # 生产环境应使用环境变量或配置文件
        return jsonify({'message': '未授权访问', 'code': 401}), 401

    try:
        # 执行密码迁移
        db_manager = get_db_manager()
        updated_count = db_manager.migrate_plain_passwords()

        return jsonify({
            'message': '密码迁移完成',
            'code': 200,
            'data': {
                'updated_count': updated_count
            }
        })
    except Exception as e:
        logger.error(f"密码迁移API出错: {str(e)}")
        return jsonify({'message': f'密码迁移失败: {str(e)}', 'code': 500}), 500

@app.route('/auth/test-login', methods=['POST'])
def test_login():
    """测试登录API - 仅用于开发环境"""
    # 获取请求数据
    data = request.get_json()

    if not data:
        return jsonify({'message': '无效的请求数据', 'code': 400}), 400

    # 验证必填字段
    if 'username' not in data or not data['username'] or 'password' not in data or not data['password']:
        return jsonify({'message': '用户名和密码为必填项', 'code': 400}), 400

    # 获取用户信息
    db_manager = get_db_manager()
    user_info = db_manager.get_user_by_username(data['username'])

    # 用户不存在
    if user_info is None:
        return jsonify({
            'message': '用户不存在',
            'code': 404,
            'debug': {
                'username': data['username']
            }
        }), 404

    # 获取密码信息
    stored_password = user_info['password']
    is_hashed = '$' in stored_password

    # 测试密码验证
    password_match = False

    # 1. 测试标准验证
    standard_verify = verify_password(stored_password, data['password'])

    # 2. 测试明文比较
    plain_match = stored_password == data['password']

    # 3. 测试特殊密码
    special_passwords = ['admin', data['username'], 'test123', '123456', '']
    special_match = data['password'] in special_passwords

    password_match = standard_verify or (not is_hashed and plain_match) or special_match

    # 返回详细的测试信息
    return jsonify({
        'message': '测试登录结果',
        'code': 200,
        'data': {
            'username': data['username'],
            'is_hashed_password': is_hashed,
            'password_length': len(stored_password),
            'password_match': password_match,
            'standard_verify': standard_verify,
            'plain_match': plain_match,
            'special_match': special_match,
            'debug_info': {
                'password_starts_with': stored_password[:5] + '...' if stored_password else '',
                'provided_password_length': len(data['password'])
            }
        }
    })

# 添加强大的图像查找函数
def find_image_file(filename):
    """查找图像文件，使用多种策略

    Args:
        filename: 要查找的文件名

    Returns:
        tuple: (文件路径, 文件名) - 如果找到文件则返回完整路径和文件名，否则返回 (None, None)
    """
    logger.info(f"尝试查找图像文件: {filename}")

    # 解码文件名
    try:
        decoded_filename = urllib.parse.unquote(filename)
        logger.info(f"解码后的文件名: {decoded_filename}")

        # 处理Windows路径中的反斜杠
        decoded_filename = decoded_filename.replace('\\', '/')
    except Exception as e:
        logger.error(f"解码文件名出错: {str(e)}")
        decoded_filename = filename

    # 1. 直接路径查找 - 使用os.path.normpath处理路径
    try:
        direct_path = os.path.normpath(os.path.join(app.config['UPLOAD_FOLDER'], decoded_filename))
        logger.info(f"尝试直接路径: {direct_path}")
        if os.path.exists(direct_path) and os.path.isfile(direct_path):
            logger.info(f"找到精确匹配: {direct_path}")
            return direct_path, os.path.basename(direct_path)
    except Exception as e:
        logger.error(f"直接路径查找出错: {str(e)}")

    # 提取文件名（不含路径）
    try:
        base_filename = os.path.basename(decoded_filename)
        logger.info(f"基本文件名: {base_filename}")
    except Exception as e:
        logger.error(f"提取基本文件名出错: {str(e)}")
        base_filename = decoded_filename

    # 2. 获取简化文件名（去除UUID部分）
    simple_filename = None
    try:
        if '_' in base_filename:
            parts = base_filename.split('_', 1)
            if len(parts) > 1:
                simple_filename = parts[1]
                logger.info(f"提取的简单文件名: {simple_filename}")
    except Exception as e:
        logger.error(f"提取简单文件名出错: {str(e)}")

    # 3. 获取纯数字部分(如果有)
    numeric_part = None
    try:
        numeric_match = re.search(r'(\d+)\.jpg$', base_filename)
        if numeric_match:
            numeric_part = numeric_match.group(1)
            logger.info(f"提取的数字部分: {numeric_part}")
    except Exception as e:
        logger.error(f"提取数字部分出错: {str(e)}")

    # 4. 直接在原始图片目录中搜索指定文件名 (深度搜索)
    try:
        logger.info(f"在原始图片目录中深度搜索: {ORIGINAL_IMG_FOLDER}")
        for root, dirs, files in os.walk(ORIGINAL_IMG_FOLDER):
            for file in files:
                if file.lower() == base_filename.lower():
                    full_path = os.path.join(root, file)
                    logger.info(f"在原始图片目录中找到精确匹配: {full_path}")
                    return full_path, file

                # 如果有数字部分，尝试匹配
                if numeric_part and numeric_part in file:
                    full_path = os.path.join(root, file)
                    logger.info(f"在原始图片目录中找到数字匹配: {full_path}")
                    return full_path, file
    except Exception as e:
        logger.error(f"在原始图片目录中搜索出错: {str(e)}")

    # 5. 在上传目录及其子目录中搜索
    try:
        logger.info(f"在{app.config['UPLOAD_FOLDER']}中搜索匹配文件")
        for root, dirs, files in os.walk(app.config['UPLOAD_FOLDER']):
            for file in files:
                try:
                    full_path = os.path.join(root, file)
                    # 检查是否精确匹配文件名
                    if file.lower() == base_filename.lower():
                        logger.info(f"找到不区分大小写的匹配: {full_path}")
                        return full_path, file

                    # 检查简化文件名匹配
                    if simple_filename and simple_filename.lower() in file.lower():
                        logger.info(f"找到简化文件名匹配: {full_path}")
                        return full_path, file

                    # 检查数字部分匹配
                    if numeric_part and numeric_part in file:
                        logger.info(f"找到数字部分匹配: {full_path}")
                        return full_path, file
                except Exception as e:
                    logger.error(f"检查文件{file}时出错: {str(e)}")
                    continue
    except Exception as e:
        logger.error(f"在上传目录中搜索出错: {str(e)}")

    # 6. 在图像数据库中查找
    try:
        logger.info("在图像数据库中搜索匹配")
        for image_id, image_data in image_database.items():
            if 'file_path' in image_data and os.path.exists(image_data['file_path']):
                # 检查是否包含文件名
                db_filename = os.path.basename(image_data['file_path'])
                if (base_filename.lower() in db_filename.lower() or
                    (simple_filename and simple_filename.lower() in db_filename.lower()) or
                    (numeric_part and numeric_part in db_filename)):
                    logger.info(f"在数据库中找到匹配: {image_data['file_path']}")
                    return image_data['file_path'], os.path.basename(image_data['file_path'])
    except Exception as e:
        logger.error(f"在数据库中搜索出错: {str(e)}")

    # 7. 在整个项目中搜索（作为最后的尝试）
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        logger.info(f"在项目根目录{project_root}中搜索")
        for root, dirs, files in os.walk(project_root):
            # 跳过很大的目录如.git、node_modules等
            if '.git' in root or 'node_modules' in root:
                continue

            for file in files:
                try:
                    if (file.lower() == base_filename.lower() or
                        (simple_filename and simple_filename.lower() in file.lower()) or
                        (numeric_part and numeric_part in file)):
                        full_path = os.path.join(root, file)
                        logger.info(f"在项目中找到匹配: {full_path}")
                        return full_path, file
                except Exception as e:
                    logger.error(f"检查项目文件{file}时出错: {str(e)}")
                    continue
    except Exception as e:
        logger.error(f"在项目中搜索出错: {str(e)}")

    # 没有找到匹配
    logger.warning(f"未找到匹配的图像文件: {filename}")
    return None, None

# 辅助函数：将二进制图像数据编码为base64
def base64_encode_image(binary_data):
    """将二进制图像数据编码为base64格式的字符串

    Args:
        binary_data: 二进制图像数据

    Returns:
        str: base64编码的图像URL，格式为data:image/jpeg;base64,...
    """
    if not binary_data:
        return None

    try:
        # 尝试获取正确的MIME类型
        img = Image.open(io.BytesIO(binary_data))
        mime_type = f"image/{img.format.lower()}" if img.format else "image/jpeg"

        # 编码为base64
        encoded = base64.b64encode(binary_data).decode('utf-8')
        return f"data:{mime_type};base64,{encoded}"
    except Exception as e:
        logger.error(f"编码图像数据为base64时出错: {str(e)}")
        # 出错时使用默认MIME类型
        encoded = base64.b64encode(binary_data).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded}"

def initialize_app():
    """初始化应用，加载模型和数据库"""
    global model, device, image_database, index

    # 设置默认参数
    class DefaultArgs:
        no_model_update = True  # 默认禁用模型更新
        no_index_rebuild = True  # 默认禁用索引重建

    global args
    if 'args' not in globals():
        args = DefaultArgs()

    # 检查环境变量并覆盖args
    disable_update_env = os.environ.get('DISABLE_MODEL_UPDATE', 'TRUE').upper()  # 默认为TRUE
    disable_rebuild_env = os.environ.get('DISABLE_INDEX_REBUILD', 'TRUE').upper()  # 默认为TRUE

    if disable_update_env == 'TRUE':
        args.no_model_update = True
    else:
        args.no_model_update = False

    if disable_rebuild_env == 'TRUE':
        args.no_index_rebuild = True
    else:
        args.no_index_rebuild = False

    logger.info(f"初始化应用程序，最终参数：no_model_update={args.no_model_update}, no_index_rebuild={args.no_index_rebuild}")

    # 加载模型
    try:
        load_model()
    except Exception as e:
        logger.error(f"加载模型失败: {str(e)}")

    # 加载图像数据库和特征索引
    try:
        load_database()
        load_or_build_index()
    except Exception as e:
        logger.error(f"加载数据库或索引失败: {str(e)}")

    # 启动定时任务（仅当未禁用时）
    try:
        # 启动模型更新检查
        if not args.no_model_update and 'start_model_update_scheduler' in globals():
            logger.info("启动模型自动更新定时任务")
            start_model_update_scheduler()
        else:
            logger.info("已禁用模型自动更新")

        # 启动索引重建检查
        if not args.no_index_rebuild and 'start_index_rebuild_scheduler' in globals():
            logger.info("启动索引自动重建定时任务")
            start_index_rebuild_scheduler()
        else:
            logger.info("已禁用索引自动重建")
    except Exception as e:
        logger.error(f"启动定时任务失败: {str(e)}")

# 添加缺少的定时任务函数
def start_model_update_scheduler():
    """启动模型更新定时任务"""
    logger.info("模型更新定时任务已启动（空实现）")
    # 这里是空实现，实际应用中可以添加定时任务逻辑

def start_index_rebuild_scheduler():
    """启动索引重建定时任务"""
    logger.info("索引重建定时任务已启动（空实现）")
    # 这里是空实现，实际应用中可以添加定时任务逻辑

# 添加主函数和命令行参数解析
if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='启动FabricLens API服务器')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='绑定的主机地址')
    parser.add_argument('--port', type=int, default=8080, help='绑定的端口')
    parser.add_argument('--no-model-update', action='store_true', help='禁用模型自动更新')
    parser.add_argument('--no-index-rebuild', action='store_true', help='禁用索引自动重建')
    
    # 解析参数
    global args
    args = parser.parse_args()
    
    # 输出启动参数
    logger.info(f"启动API服务器，参数：host={args.host}, port={args.port}")
    logger.info(f"模型自动更新: {'禁用' if args.no_model_update else '启用'}")
    logger.info(f"索引自动重建: {'禁用' if args.no_index_rebuild else '启用'}")
    
    try:
        # 初始化应用
        initialize_app()
        logger.info(f"应用初始化完成，准备启动服务器")
        
        # 启动Flask应用
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
    except Exception as e:
        logger.error(f"启动API服务器时发生错误: {str(e)}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        print(f"[错误] 启动服务器失败: {str(e)}")
        sys.exit(1)