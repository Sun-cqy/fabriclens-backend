#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import sqlite3
import argparse
from pathlib import Path
import numpy as np
import traceback
from PIL import Image

# 添加项目根目录到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.api_server import analyze_colors, predict_patterns, predict_styles, predict_materials

def setup_db_connection(db_path):
    """建立数据库连接"""
    return sqlite3.connect(db_path)

def get_images_to_process(db_conn, force_reanalyze=False):
    """获取需要处理的图像列表

    Args:
        db_conn: 数据库连接
        force_reanalyze: 是否强制重新分析所有图像

    Returns:
        list: 需要处理的图像ID和路径列表
    """
    cursor = db_conn.cursor()

    if force_reanalyze:
        # 获取所有图像，使用json_extract获取file_path
        cursor.execute("""
        SELECT id, json_extract(metadata, '$.file_path') as file_path
        FROM images
        """)
    else:
        # 只获取尚未分析的图像（颜色为空的图像）
        cursor.execute("""
        SELECT id, json_extract(metadata, '$.file_path') as file_path
        FROM images
        WHERE colors IS NULL OR colors = '[]'
        """)

    return cursor.fetchall()

def update_image_analysis(db_conn, image_id, colors, color_percentages, styles, materials, patterns, features=None):
    """更新图像分析结果到数据库

    Args:
        db_conn: 数据库连接
        image_id: 图像ID
        colors: 颜色列表
        color_percentages: 颜色百分比列表
        styles: 风格列表 (新增)
        materials: 材质列表 (新增)
        patterns: 图案列表
        features: 特征向量（可选）
    """
    cursor = db_conn.cursor()

    # 将颜色和百分比组合成JSON格式
    colors_json = json.dumps(colors, ensure_ascii=False)
    styles_json = json.dumps(styles, ensure_ascii=False)
    materials_json = json.dumps(materials, ensure_ascii=False)
    patterns_json = json.dumps(patterns, ensure_ascii=False)

    # 获取当前的metadata
    cursor.execute("SELECT metadata FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    if row and row[0]:
        try:
            metadata = json.loads(row[0])
        except:
            metadata = {}
    else:
        metadata = {}

    # 将颜色百分比添加到metadata中
    # 确保所有numpy类型都转换为Python原生类型
    if color_percentages is not None:
        color_percentages = [float(p) if isinstance(p, np.number) else p for p in color_percentages]
    
    metadata['color_percentages'] = color_percentages
    metadata_json = json.dumps(metadata, ensure_ascii=False)

    # 准备更新语句
    update_query = """
    UPDATE images
    SET colors = ?, styles = ?, materials = ?, patterns = ?, metadata = ?
    WHERE id = ?
    """

    # 执行更新
    cursor.execute(update_query, (colors_json, styles_json, materials_json, patterns_json, metadata_json, image_id))
    db_conn.commit()

    # 如果提供了特征向量，也更新
    if features is not None:
        features_blob = features.tobytes()
        cursor.execute("UPDATE images SET feature_vector = ? WHERE id = ?", (features_blob, image_id))
        db_conn.commit()

def get_feature_vector_from_db(db_conn, image_id):
    """从数据库获取图像的特征向量
    
    Args:
        db_conn: 数据库连接
        image_id: 图像ID
        
    Returns:
        np.ndarray: 特征向量，如果不存在则返回None
    """
    cursor = db_conn.cursor()
    cursor.execute("SELECT feature_vector FROM images WHERE id = ?", (image_id,))
    result = cursor.fetchone()
    
    if result and result[0]:
        # 将二进制blob转换为numpy数组
        feature_vector = np.frombuffer(result[0], dtype=np.float32)
        return feature_vector
    
    return None

def process_image(image_id, image_path, base_path, db_conn):
    """处理单张图像，提取特征并分析颜色和图案
    
    首先尝试从数据库获取特征向量，如果不存在则提取并存储

    Args:
        image_id: 图像ID
        image_path: 图像相对路径
        base_path: 图像基础路径
        db_conn: 数据库连接

    Returns:
        tuple: (颜色列表, 颜色百分比列表, 风格列表, 材质列表, 图案列表, 特征向量)
    """
    # 构建完整路径
    full_path = os.path.join(base_path, image_path)

    if not os.path.exists(full_path):
        print(f"错误: 图像不存在 - {full_path}")
        return None, None, None, None, None, None

    try:
        # 首先尝试从数据库获取特征向量
        features = get_feature_vector_from_db(db_conn, image_id)
        
        if features is not None:
            print(f"  使用数据库中已有的特征向量")
        else:
            # 数据库中没有特征向量，无法继续
            print(f"  错误: 数据库中没有特征向量，无法分析")
            return None, None, None, None, None, None

        # 分析颜色
        colors, color_percentages = analyze_colors(full_path)

        # 预测风格 (新增)
        styles = predict_styles(features)

        # 预测材质 (新增)
        materials = predict_materials(features)

        # 预测图案
        patterns = predict_patterns(features, full_path)

        return colors, color_percentages, styles, materials, patterns, features

    except Exception as e:
        print(f"处理图像出错 (ID: {image_id}): {str(e)}")
        traceback.print_exc()
        return ['未知'], [100], ['现代'], ['棉'], ['图案'], None

def main():
    """主函数，处理命令行参数并执行批量分析"""
    parser = argparse.ArgumentParser(description='批量分析图像颜色和图案')
    parser.add_argument('--db', type=str, 
                        default=r'D:\fabriclens\fabriclens-backend\data\image_database.db', 
                        help='数据库文件路径')
    parser.add_argument('--images', type=str, 
                        default=r'D:\fabriclens\fabriclens-backend\data\uploads', 
                        help='图像目录路径')
    parser.add_argument('--force', action='store_true', 
                        help='强制重新分析所有图像')
    parser.add_argument('--model', type=str, 
                        default=r'D:\fabriclens\fabriclens-backend\checkpoints\best.pth', 
                        help='特征提取模型路径')
    parser.add_argument('--skip-feature-extraction', action='store_true',
                        help='跳过特征提取，只使用数据库中已有的特征向量')
    args = parser.parse_args()

    # 确保路径存在
    db_path = os.path.abspath(args.db)
    images_path = os.path.abspath(args.images)
    model_path = os.path.abspath(args.model)

    print(f"数据库路径: {db_path}")
    print(f"图像目录: {images_path}")
    print(f"模型路径: {model_path}")

    if not os.path.exists(db_path):
        print(f"错误: 数据库文件不存在 - {db_path}")
        sys.exit(1)

    if not os.path.exists(images_path):
        print(f"错误: 图像目录不存在 - {images_path}")
        sys.exit(1)

    # 连接数据库
    db_conn = setup_db_connection(db_path)

    # 初始化参数
    if not args.skip_feature_extraction:
        # 检查数据库中是否有足够的特征向量
        cursor = db_conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM images WHERE feature_vector IS NOT NULL")
        feature_count = cursor.fetchone()[0]
        
        if feature_count == 0:
            print("警告: 数据库中没有特征向量，无法进行分析")
            print("请先运行特征提取程序，或者使用 --skip-feature-extraction 参数跳过特征提取")
            sys.exit(1)
        else:
            print(f"数据库中有 {feature_count} 个特征向量")
    else:
        print("跳过特征提取，只使用数据库中已有的特征向量")

    try:
        # 获取需要处理的图像
        images = get_images_to_process(db_conn, args.force)
        print(f"需要处理的图像数量: {len(images)}")

        # 处理每张图像
        for i, (image_id, image_path) in enumerate(images):
            print(f"处理图像 [{i+1}/{len(images)}] ID: {image_id}, 路径: {image_path}")

            # 如果跳过特征提取，先检查数据库中是否有特征向量
            if args.skip_feature_extraction:
                features = get_feature_vector_from_db(db_conn, image_id)
                if features is None:
                    print(f"  警告: 数据库中没有图像 {image_id} 的特征向量，无法分析")
                    continue
                
                # 使用数据库中的特征向量进行分析
                colors, color_percentages = analyze_colors(os.path.join(images_path, image_path))
                styles = predict_styles(features)
                materials = predict_materials(features)
                patterns = predict_patterns(features, os.path.join(images_path, image_path))
                
                # 更新分析结果
                update_image_analysis(db_conn, image_id, colors, color_percentages, styles, materials, patterns)
                print(f"  完成: 颜色={colors}, 占比={color_percentages}, 风格={styles}, 材质={materials}, 图案={patterns}")
            else:
                # 使用特征提取器处理图像
                colors, percentages, styles, materials, patterns, features = process_image(
                    image_id, image_path, images_path, db_conn
                )

                if colors:
                    update_image_analysis(db_conn, image_id, colors, percentages, styles, materials, patterns, features)
                    print(f"  完成: 颜色={colors}, 占比={percentages}, 风格={styles}, 材质={materials}, 图案={patterns}")
                else:
                    print(f"  跳过: 处理失败")

        print("批量处理完成!")

    finally:
        # 关闭数据库连接
        db_conn.close()

if __name__ == "__main__":
    main()


