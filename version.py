#!/usr/bin/env python3
"""
思源智伴Mindmate版本信息
"""

__version__ = "0.1.0"
__version_info__ = (0, 1, 0)
__author__ = "Liii-y"
__email__ = "906146518@qq.com"
__description__ = "思源智伴Mindmate - 基于LangChain的智能多智能体教学对话系统"

# 版本历史
VERSION_HISTORY = {
    "0.1.0": {
        "date": "2025-08-02",
        "description": "初始版本发布",
        "features": [
            "多智能体对话系统",
            "DeepSeek V3集成", 
            "增强型日志系统",
            "智能意图识别",
            "专业教学Agent集合",
            "现代化Web界面"
        ]
    }
}

def get_version():
    """获取当前版本号"""
    return __version__

def get_version_info():
    """获取版本信息元组"""
    return __version_info__

def get_full_version_info():
    """获取完整版本信息"""
    return {
        "version": __version__,
        "version_info": __version_info__,
        "author": __author__,
        "email": __email__,
        "description": __description__
    }

if __name__ == "__main__":
    print(f"思源智伴Mindmate v{__version__}")
    print(f"作者: {__author__}")
    print(f"邮箱: {__email__}")
    print(f"描述: {__description__}")