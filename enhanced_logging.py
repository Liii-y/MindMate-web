#!/usr/bin/env python3
"""
增强型日志系统
提供精炼、简洁、专业的日志输出，支持颜色显示
"""

import os
import sys
import logging
import logging.handlers
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
from enum import Enum

class LogColors:
    """日志颜色定义"""
    RESET = '\033[0m'
    BOLD = '\033[1m'
    
    # 日志级别颜色
    DEBUG = '\033[36m'    # 青色
    INFO = '\033[32m'     # 绿色
    WARNING = '\033[33m'  # 黄色
    ERROR = '\033[31m'    # 红色
    CRITICAL = '\033[95m' # 紫色
    
    # 组件颜色
    TIMESTAMP = '\033[90m'  # 灰色
    MODULE = '\033[94m'     # 蓝色
    FUNCTION = '\033[96m'   # 亮青色

class LogLevel(Enum):
    """日志级别枚举"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class ColoredConsoleFormatter(logging.Formatter):
    """彩色控制台格式化器"""
    
    def __init__(self):
        super().__init__()
        self.level_colors = {
            'DEBUG': LogColors.DEBUG,
            'INFO': LogColors.INFO,
            'WARNING': LogColors.WARNING,
            'ERROR': LogColors.ERROR,
            'CRITICAL': LogColors.CRITICAL
        }
    
    def format(self, record):
        # 获取级别颜色
        level_color = self.level_colors.get(record.levelname, LogColors.RESET)
        
        # 格式化时间戳
        timestamp = datetime.fromtimestamp(record.created).strftime('%H:%M:%S')
        colored_timestamp = f"{LogColors.TIMESTAMP}[{timestamp}]{LogColors.RESET}"
        
        # 格式化级别
        level_padded = f"{record.levelname:8}"
        colored_level = f"{level_color}{level_padded}{LogColors.RESET}"
        
        # 格式化模块信息
        module_info = f"{record.module}"
        if hasattr(record, 'funcName') and record.funcName != '<module>':
            module_info += f".{record.funcName}"
        colored_module = f"{LogColors.MODULE}{module_info:20}{LogColors.RESET}"
        
        # 格式化消息
        message = record.getMessage()
        
        # 构建最终日志
        log_line = f"{colored_timestamp} {colored_level} {colored_module} {message}"
        
        # 添加异常信息
        if record.exc_info:
            log_line += f"\n{LogColors.ERROR}Exception: {self.formatException(record.exc_info)}{LogColors.RESET}"
        
        return log_line

class CompactFileFormatter(logging.Formatter):
    """紧凑文件格式化器"""
    
    def format(self, record):
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        level = record.levelname[0]  # 只取首字母
        module = record.module
        
        # 简洁的文件日志格式
        log_line = f"{timestamp} {level} {module:12} {record.getMessage()}"
        
        if record.exc_info:
            log_line += f" | Exception: {record.exc_text or self.formatException(record.exc_info)}"
        
        return log_line

class StructuredJSONFormatter(logging.Formatter):
    """结构化JSON格式化器"""
    
    def format(self, record):
        log_entry = {
            "ts": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "msg": record.getMessage(),
            "func": getattr(record, 'funcName', None),
            "line": getattr(record, 'lineno', None)
        }
        
        # 添加自定义字段
        if hasattr(record, 'extra_data'):
            log_entry.update(record.extra_data)
        
        # 添加异常信息
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry, ensure_ascii=False, separators=(',', ':'))

class EnhancedLogger:
    """增强型日志器"""
    
    def __init__(self, name: str = "mindmate", level: str = "INFO", log_dir: str = "logs"):
        self.name = name
        self.log_dir = log_dir
        self.logger = logging.getLogger(name)
        self._setup_logger(level)
        self._metrics = {}
    
    def _setup_logger(self, level: str):
        """设置日志器"""
        # 确保日志目录存在
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        
        # 设置日志级别
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        self.logger.handlers.clear()
        
        # 控制台处理器 - 彩色输出
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ColoredConsoleFormatter())
        console_handler.setLevel(logging.INFO)
        self.logger.addHandler(console_handler)
        
        # 主日志文件 - 紧凑格式
        main_handler = logging.handlers.RotatingFileHandler(
            os.path.join(self.log_dir, "app.log"),
            maxBytes=5*1024*1024,  # 5MB
            backupCount=3,
            encoding='utf-8'
        )
        main_handler.setFormatter(CompactFileFormatter())
        self.logger.addHandler(main_handler)
        
        # 错误日志文件 - 详细格式
        error_handler = logging.handlers.RotatingFileHandler(
            os.path.join(self.log_dir, "error.log"),
            maxBytes=2*1024*1024,  # 2MB
            backupCount=2,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(StructuredJSONFormatter())
        self.logger.addHandler(error_handler)
        
        # 设置第三方库日志级别
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("requests").setLevel(logging.WARNING)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)
    
    def debug(self, msg: str, **kwargs):
        """调试日志"""
        self._log(logging.DEBUG, msg, **kwargs)
    
    def info(self, msg: str, **kwargs):
        """信息日志"""
        self._log(logging.INFO, msg, **kwargs)
    
    def warning(self, msg: str, **kwargs):
        """警告日志"""
        self._log(logging.WARNING, msg, **kwargs)
    
    def error(self, msg: str, exc_info: bool = False, **kwargs):
        """错误日志"""
        self._log(logging.ERROR, msg, exc_info=exc_info, **kwargs)
    
    def critical(self, msg: str, exc_info: bool = False, **kwargs):
        """严重错误日志"""
        self._log(logging.CRITICAL, msg, exc_info=exc_info, **kwargs)
    
    def _log(self, level: int, msg: str, exc_info: bool = False, **kwargs):
        """内部日志方法"""
        extra = {}
        if kwargs:
            extra['extra_data'] = kwargs
        
        self.logger.log(level, msg, exc_info=exc_info, extra=extra)
    
    def start_timer(self, operation: str):
        """开始计时"""
        self._metrics[operation] = time.time()
        self.debug(f"开始计时: {operation}")
    
    def end_timer(self, operation: str, **kwargs):
        """结束计时"""
        if operation in self._metrics:
            duration = time.time() - self._metrics[operation]
            del self._metrics[operation]
            self.info(f"计时结束: {operation}", duration=f"{duration:.3f}s", **kwargs)
            return duration
        return None
    
    def log_api_call(self, endpoint: str, method: str, status_code: int, duration: float):
        """记录API调用"""
        if status_code >= 400:
            self.error(f"API调用失败: {method} {endpoint}", 
                      status=status_code, duration=f"{duration:.3f}s")
        else:
            self.info(f"API调用: {method} {endpoint}", 
                     status=status_code, duration=f"{duration:.3f}s")
    
    def log_llm_call(self, agent: str, intent: str, response_length: int, duration: float):
        """记录LLM调用"""
        self.info(f"LLM调用: {agent}", 
                 intent=intent, 
                 response_len=response_length, 
                 duration=f"{duration:.3f}s")
    
    def log_cache_operation(self, operation: str, key: str, hit: bool = None):
        """记录缓存操作"""
        cache_key = key[:20] + "..." if len(key) > 20 else key
        if hit is not None:
            status = "命中" if hit else "未命中"
            self.debug(f"缓存{status}: {operation}", key=cache_key)
        else:
            self.debug(f"缓存操作: {operation}", key=cache_key)
    
    def log_startup(self, component: str, status: str, **kwargs):
        """记录启动日志"""
        if status == "success":
            self.info(f"✅ {component} 启动成功", **kwargs)
        elif status == "failed":
            self.error(f"❌ {component} 启动失败", **kwargs)
        elif status == "warning":
            self.warning(f"⚠️ {component} 启动异常", **kwargs)
    
    def log_request(self, method: str, path: str, status_code: int, 
                   duration: float, ip: str = None):
        """记录HTTP请求"""
        self.info(f"HTTP {method} {path}", 
                 status=status_code, 
                 duration=f"{duration:.3f}s",
                 ip=ip)

def get_logger(name: str = "mindmate", level: str = "INFO", log_dir: str = "logs") -> EnhancedLogger:
    """获取增强型日志器实例"""
    return EnhancedLogger(name, level, log_dir)

# 兼容性函数
def setup_advanced_logging(log_level: str = "INFO", log_dir: str = "logs"):
    """兼容旧版本的设置函数"""
    enhanced_logger = get_logger("mindmate", log_level, log_dir)
    
    # 返回兼容的对象
    class CompatLogger:
        def __init__(self, enhanced_logger):
            self.enhanced = enhanced_logger
        
        def info(self, msg): self.enhanced.info(msg)
        def warning(self, msg): self.enhanced.warning(msg)
        def error(self, msg, exc_info=False): self.enhanced.error(msg, exc_info=exc_info)
        def debug(self, msg): self.enhanced.debug(msg)
    
    class CompatPerformanceLogger:
        def __init__(self, enhanced_logger):
            self.enhanced = enhanced_logger
        
        def log_llm_call(self, agent, intent, response_length, duration):
            self.enhanced.log_llm_call(agent, intent, response_length, duration)
        
        def log_cache_operation(self, operation, key, hit):
            self.enhanced.log_cache_operation(operation, key, hit)
    
    return CompatLogger(enhanced_logger), CompatPerformanceLogger(enhanced_logger)