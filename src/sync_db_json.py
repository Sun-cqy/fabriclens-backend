import sqlite3
import json
import os
import time
import logging

# 配置日志
LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
os.makedirs(LOG_PATH, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_PATH, "database_sync.log"), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 常量定义
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'image_database.db')
JSON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'image_database.json')
BACKUP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'image_database.json.bak')

def backup_json():
    """备份当前的JSON文件"""
    if os.path.exists(JSON_PATH):
        logger.info(f"备份当前JSON文件到 {BACKUP_PATH}")
        try:
            with open(JSON_PATH, 'r', encoding='utf-8') as f_in:
                with open(BACKUP_PATH, 'w', encoding='utf-8') as f_out:
                    f_out.write(f_in.read())
            return True
        except Exception as e:
            logger.error(f"备份JSON文件失败: {str(e)}")
            return False
    return False

def export_db_to_json():
    """从SQLite数据库导出数据到JSON文件"""
    try:
        start_time = time.time()
        logger.info(f"开始从数据库 {DB_PATH} 导出数据到 {JSON_PATH}")

        # 连接到SQLite数据库
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row  # 使用行工厂以便通过列名访问数据
        cursor = conn.cursor()

        # 获取所有图像 - 使用upload_time
        cursor.execute('''
        SELECT id, name, upload_time, colors, styles, materials, patterns, metadata, feature_vector IS NOT NULL AS has_feature
        FROM images
        ''')
        rows = cursor.fetchall()

        # 创建JSON对象
        image_db = {}
        for row in rows:
            # 获取基本信息
            image_id = row['id']
            image_db[image_id] = {
                'id': image_id,
                'name': row['name'],
                'upload_time': row['upload_time'],  # 保留upload_time作为顶层字段
                'has_feature': bool(row['has_feature'])
            }

            # 添加解析的JSON列
            try:
                image_db[image_id]['colors'] = json.loads(row['colors']) if row['colors'] else []
            except:
                image_db[image_id]['colors'] = []

            try:
                image_db[image_id]['styles'] = json.loads(row['styles']) if row['styles'] else []
            except:
                image_db[image_id]['styles'] = []

            try:
                image_db[image_id]['materials'] = json.loads(row['materials']) if row['materials'] else []
            except:
                image_db[image_id]['materials'] = []

            try:
                image_db[image_id]['patterns'] = json.loads(row['patterns']) if row['patterns'] else []
            except:
                image_db[image_id]['patterns'] = []

            # 处理元数据
            try:
                if row['metadata']:
                    metadata = json.loads(row['metadata'])

                    # 确保metadata中没有upload_time字段
                    if 'upload_time' in metadata:
                        logger.warning(f"从图像 {image_id} 的元数据中移除upload_time字段")
                        del metadata['upload_time']

                    # 把元数据中的重要信息直接放到顶层
                    if 'file_path' in metadata:
                        image_db[image_id]['file_path'] = metadata['file_path']

                    if 'url' in metadata:
                        image_db[image_id]['url'] = metadata['url']

                    if 'category' in metadata:
                        image_db[image_id]['category'] = metadata['category']

                    # 添加colorPercentages到顶层
                    if 'colorPercentages' in metadata:
                        image_db[image_id]['colorPercentages'] = metadata['colorPercentages']

                    # 保留完整的元数据（不包含upload_time）
                    image_db[image_id]['metadata'] = metadata
            except Exception as e:
                logger.warning(f"处理图像 {image_id} 的元数据时出错: {str(e)}")
                image_db[image_id]['metadata'] = {}

        # 将JSON对象写入文件
        with open(JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump(image_db, f, ensure_ascii=False, indent=2)

        end_time = time.time()
        duration = end_time - start_time
        logger.info(f"导出完成。共导出 {len(image_db)} 张图像，耗时 {duration:.2f} 秒")

        conn.close()
        return len(image_db)

    except Exception as e:
        logger.error(f"导出数据库到JSON失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 0

def main():
    """主函数"""
    logger.info("=== 开始数据库与JSON同步 ===")
    logger.info(f"数据库路径: {DB_PATH}")
    logger.info(f"JSON路径: {JSON_PATH}")

    # 检查数据库文件是否存在
    if not os.path.exists(DB_PATH):
        logger.error(f"数据库文件不存在: {DB_PATH}")
        return

    # 检查JSON目录是否存在
    json_dir = os.path.dirname(JSON_PATH)
    if not os.path.exists(json_dir):
        logger.info(f"创建JSON目录: {json_dir}")
        os.makedirs(json_dir, exist_ok=True)

    # 备份当前JSON文件
    backup_json()

    # 从数据库导出到JSON
    export_count = export_db_to_json()
    logger.info(f"同步完成。导出 {export_count} 张图像到JSON文件")

    logger.info("=== 数据库与JSON同步完成 ===")

if __name__ == "__main__":
    main()