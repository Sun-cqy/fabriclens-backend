#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FabricLens 后端包初始化文件
"""

import os
import sys
import subprocess
import warnings

# 版本信息
__version__ = '1.0.0'

# 检查是否在正确的环境中
tf_available = False

try:
    # 尝试导入 TensorFlow
    import tensorflow as tf
    import tensorflow.keras as keras
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
    from tensorflow.keras.models import Model
    tf_available = True
except ImportError:
    # 如果当前环境中没有 TensorFlow，尝试使用 conda 环境
    try:
        # 检查是否有 fabriclens-backend_env 环境
        result = subprocess.run(['conda', 'env', 'list'], capture_output=True, text=True)
        if 'fabriclens-backend_env' in result.stdout:
            warnings.warn(
                "TensorFlow 未在当前环境中安装，但在 fabriclens-backend_env 环境中可用。"
                "\n请使用以下命令激活正确的环境："
                "\nconda activate fabriclens-backend_env"
            )
        else:
            warnings.warn(
                "TensorFlow 未安装。请使用以下命令安装："
                "\npip install tensorflow"
            )
    except Exception:
        warnings.warn(
            "TensorFlow 未安装。请使用以下命令安装："
            "\npip install tensorflow"
        )

    # 创建空模块以避免导入错误
    import types
    tf = types.ModuleType('tensorflow')
    keras = types.ModuleType('keras')
    VGG16 = lambda **kwargs: None
    preprocess_input = lambda x: x
    Model = lambda **kwargs: None

    # 添加到 sys.modules
    sys.modules['tensorflow'] = tf
    sys.modules['tensorflow.keras'] = keras
    sys.modules['keras'] = keras
