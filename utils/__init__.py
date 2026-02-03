"""
工具模块

该模块提供多种通用工具函数，用于支持RAG系统的各个组件。

主要功能：
1. 日志配置：设置和管理日志记录
2. 文本处理：文本清理、分词等操作
3. 文件操作：读写文件、JSON处理等
4. 时间工具：计时器装饰器和上下文管理器
5. 哈希工具：生成文本哈希值
6. 数据处理：批处理、展平列表等
7. 配置工具：加载配置文件
8. 进度条工具：显示处理进度
9. 错误处理：重试装饰器
10. 环境变量工具：获取环境变量
11. 字符串工具：文本截断、批量替换等
12. 字典工具：安全获取嵌套值、合并字典等
13. 列表工具：去重、排序等
14. 数值工具：归一化、裁剪值等
15. 路径工具：获取项目根目录、连接路径等

使用示例：
    from utils import setup_logger, timer, clean_text
    
    # 设置日志
    logger = setup_logger()
    
    # 使用计时器
    @timer
    def process_data(data):
        # 处理数据
        pass
    
    # 清理文本
    cleaned_text = clean_text("  这是一段文本  \n")
"""

from .helpers import (
    # 日志配置
    setup_logger,
    
    # 文本处理工具
    clean_text,
    tokenize_text,
    
    # 文件操作工具
    read_file,
    write_file,
    read_json,
    write_json,
    
    # 时间工具
    timer,
    Timer,
    
    # 哈希工具
    generate_hash,
    
    # 数据处理工具
    batch_process,
    flatten_list,
    
    # 配置工具
    load_config,
    
    # 进度条工具
    progress_bar,
    
    # 错误处理工具
    retry,
    
    # 环境变量工具
    get_env_var,
    
    # 字符串工具
    truncate_text,
    replace_multiple,
    
    # 字典工具
    safe_get,
    merge_dicts,
    
    # 列表工具
    unique_list,
    sort_by_key,
    
    # 数值工具
    normalize_score,
    clip_value,
    
    # 路径工具
    get_project_root,
    join_paths,
    ensure_directory
)

__all__ = [
    # 日志配置
    "setup_logger",
    
    # 文本处理工具
    "clean_text",
    "tokenize_text",
    
    # 文件操作工具
    "read_file",
    "write_file",
    "read_json",
    "write_json",
    
    # 时间工具
    "timer",
    "Timer",
    
    # 哈希工具
    "generate_hash",
    
    # 数据处理工具
    "batch_process",
    "flatten_list",
    
    # 配置工具
    "load_config",
    
    # 进度条工具
    "progress_bar",
    
    # 错误处理工具
    "retry",
    
    # 环境变量工具
    "get_env_var",
    
    # 字符串工具
    "truncate_text",
    "replace_multiple",
    
    # 字典工具
    "safe_get",
    "merge_dicts",
    
    # 列表工具
    "unique_list",
    "sort_by_key",
    
    # 数值工具
    "normalize_score",
    "clip_value",
    
    # 路径工具
    "get_project_root",
    "join_paths",
    "ensure_directory"
]
