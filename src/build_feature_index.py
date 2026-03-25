import os
# 解决OpenMP重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import torch
import numpy as np
import sqlite3
import logging
import faiss
from PIL import Image
import traceback
import json
import argparse

# 获取项目根目录的绝对路径
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(ROOT_DIR, "features_index_build.log"), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 设置常量（使用绝对路径）
MODEL_PATH = os.path.join(ROOT_DIR, 'checkpoints', 'best.pth')
IMAGE_DATABASE = os.path.join(ROOT_DIR, 'data', 'image_database.db')
FEATURE_INDEX_PATH = os.path.join(ROOT_DIR, 'data', 'feature_index.bin')
FEATURE_INDEX_IDS_PATH = os.path.join(ROOT_DIR, 'data', 'feature_index_ids.json')

# 导入模型定义
try:
    from models import HomeTextileNet
except ImportError:
    try:
        from src.models import HomeTextileNet
    except ImportError:
        logger.error("无法导入HomeTextileNet模型类，请确保models.py文件正确放置")
        sys.exit(1)

class FeatureExtractor:
    def __init__(self, model_path=MODEL_PATH, use_gpu=True):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        self.model = None
        logger.info(f"使用设备: {self.device}")

    def load_model(self):
        logger.info(f"从{self.model_path}加载模型...")
        try:
            self.model = HomeTextileNet(embedding_dim=512, dropout_rate=0.2)
            if os.path.exists(self.model_path):
                checkpoint = torch.load(self.model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                self.model = self.model.to(self.device)
                self.model.eval()
                logger.info("模型加载成功")
                return True
            else:
                logger.error(f"模型文件不存在: {self.model_path}")
                return False
        except Exception as e:
            logger.error(f"加载模型出错: {str(e)}")
            logger.error(traceback.format_exc())
            return False

    def extract_features(self, image_path):
        try:
            if not os.path.exists(image_path):
                logger.error(f"图像文件不存在: {image_path}")
                return None

            # 加载并预处理图像
            image = Image.open(image_path).convert('RGB')

            # 记录原始尺寸
            original_width, original_height = image.size

            # 对于小图像，先放大
            if original_width < 224 or original_height < 224:
                scale_factor = max(224 / original_width, 224 / original_height)
                new_width = int(original_width * scale_factor)
                new_height = int(original_height * scale_factor)
                image = image.resize((new_width, new_height), Image.LANCZOS)

            # 调整为模型输入尺寸
            image = image.resize((224, 224), Image.LANCZOS)

            # 转换为张量
            image_tensor = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255.0

            # 应用ImageNet均值和标准差标准化
            image_tensor[0] = (image_tensor[0] - 0.485) / 0.229
            image_tensor[1] = (image_tensor[1] - 0.456) / 0.224
            image_tensor[2] = (image_tensor[2] - 0.406) / 0.225

            # 添加批次维度并移动到设备
            image_tensor = image_tensor.unsqueeze(0).to(self.device)

            # 提取特征
            with torch.no_grad():
                features = self.model(image_tensor).cpu().numpy()

            return features
        except Exception as e:
            logger.error(f"从图像{image_path}提取特征时出错: {str(e)}")
            logger.error(traceback.format_exc())
            return None

class DatabaseManager:
    def __init__(self, db_path=IMAGE_DATABASE):
        self.db_path = db_path
        self.conn = None
        self.cursor = None

    def connect(self):
        try:
            # 确保数据库目录存在
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

            # 连接到数据库
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()

            # 检查表是否存在
            self.cursor.execute('''SELECT name FROM sqlite_master WHERE type='table' AND name='images' ''')
            if not self.cursor.fetchone():
                logger.error(f"数据库中不存在images表")
                return False

            logger.info(f"成功连接到SQLite数据库: {self.db_path}")
            return True
        except Exception as e:
            logger.error(f"连接数据库失败: {str(e)}")
            logger.error(traceback.format_exc())
            return False

    def close(self):
        if self.conn:
            self.conn.close()
            logger.info("数据库连接已关闭")

    def get_all_images(self):
        try:
            # 使用json_extract函数从元数据中提取file_path
            self.cursor.execute('''
            SELECT id, name, json_extract(metadata, '$.file_path') as file_path
            FROM images
            ''')
            rows = self.cursor.fetchall()
            images = []

            for row in rows:
                image_id, name, file_path = row

                images.append({
                    'id': image_id,
                    'name': name,
                    'file_path': file_path
                })

            logger.info(f"从数据库中检索到{len(images)}个图像记录")
            return images
        except Exception as e:
            logger.error(f"获取图像记录时出错: {str(e)}")
            logger.error(traceback.format_exc())
            return []

    def update_feature_vector(self, image_id, feature_vector):
        try:
            # 将numpy数组转换为二进制blob
            feature_blob = feature_vector.tobytes() if feature_vector is not None else None

            # 更新数据库
            self.cursor.execute(
                'UPDATE images SET feature_vector = ? WHERE id = ?',
                (feature_blob, image_id)
            )
            self.conn.commit()
            return True
        except Exception as e:
            logger.error(f"更新图像{image_id}的特征向量时出错: {str(e)}")
            logger.error(traceback.format_exc())
            return False

def build_faiss_index(features, image_ids):
    try:
        if not features:
            logger.warning("没有特征向量，无法构建索引")
            return None

        # 合并特征向量
        features_array = np.vstack(features).astype(np.float32)

        # 创建索引
        d = features_array.shape[1]  # 特征维度
        index = faiss.IndexFlatL2(d)

        # 添加向量到索引
        index.add(features_array)

        # 保存索引到文件
        index_dir = os.path.dirname(FEATURE_INDEX_PATH)
        os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(index, FEATURE_INDEX_PATH)
        
        # 保存索引ID映射
        with open(FEATURE_INDEX_IDS_PATH, 'w', encoding='utf-8') as f:
            json.dump(image_ids, f)
        logger.info(f"索引ID映射已保存到: {FEATURE_INDEX_IDS_PATH}")

        logger.info(f"索引已保存到: {FEATURE_INDEX_PATH}")
        return index
    except Exception as e:
        logger.error(f"构建FAISS索引时出错: {str(e)}")
        logger.error(traceback.format_exc())
        return None

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='构建图像特征向量和索引')
    parser.add_argument('--model', type=str, help='模型文件路径')
    parser.add_argument('--db', type=str, help='数据库文件路径')
    parser.add_argument('--output', type=str, help='索引输出路径')
    args = parser.parse_args()

    # 如果提供了命令行参数，则覆盖默认值
    model_path = args.model if args.model else MODEL_PATH
    db_path = args.db if args.db else IMAGE_DATABASE
    index_path = args.output if args.output else FEATURE_INDEX_PATH

    logger.info("======= 开始构建特征向量和索引 =======")
    logger.info(f"模型路径: {model_path}")
    logger.info(f"数据库路径: {db_path}")
    logger.info(f"索引输出路径: {index_path}")
    
    start_time = time.time()

    # 加载模型
    extractor = FeatureExtractor(model_path=model_path)
    if not extractor.load_model():
        logger.error("无法加载模型，程序退出")
        return

    # 连接数据库
    db = DatabaseManager(db_path=db_path)
    if not db.connect():
        logger.error("无法连接数据库，程序退出")
        return

    try:
        # 获取所有图像记录
        images = db.get_all_images()
        logger.info(f"准备处理{len(images)}张图像")

        # 提取特征并更新数据库
        features = []
        image_ids = []
        success_count = 0
        failure_count = 0

        # 处理图像
        total_images = len(images)
        for idx, image in enumerate(images):
            image_id = image['id']
            file_path = image.get('file_path')

            # 每10%或每20张图片打印一次进度
            if idx % max(1, total_images // 10) == 0 or idx % 20 == 0:
                percent = idx / total_images * 100 if total_images > 0 else 0
                logger.info(f"处理进度: {idx}/{total_images} ({percent:.1f}%)")

            if not file_path or not os.path.exists(file_path):
                logger.warning(f"图像{image_id}的文件路径不存在: {file_path}")
                failure_count += 1
                continue

            # 提取特征
            feature = extractor.extract_features(file_path)
            if feature is None:
                logger.warning(f"无法从图像{image_id}提取特征")
                failure_count += 1
                continue

            # 更新数据库
            if db.update_feature_vector(image_id, feature):
                features.append(feature)
                image_ids.append(image_id)
                success_count += 1
            else:
                failure_count += 1

        logger.info(f"特征提取完成: 成功{success_count}张，失败{failure_count}张")

        # 构建FAISS索引
        if features:
            index = build_faiss_index(features, image_ids)
            if index:
                logger.info(f"索引构建成功，包含{index.ntotal}个向量")
            else:
                logger.error("索引构建失败")
        else:
            logger.warning("没有成功提取的特征，无法构建索引")

    except Exception as e:
        logger.error(f"处理过程中发生错误: {str(e)}")
        logger.error(traceback.format_exc())
    finally:
        # 关闭数据库连接
        db.close()

    # 计算总耗时
    end_time = time.time()
    duration = end_time - start_time
    hours, remainder = divmod(duration, 3600)
    minutes, seconds = divmod(remainder, 60)
    logger.info(f"处理完成，总耗时: {int(hours)}小时{int(minutes)}分钟{seconds:.2f}秒")
    logger.info("======= 结束构建特征向量和索引 =======")

if __name__ == "__main__":
    main()
