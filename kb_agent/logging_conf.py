# logging_conf.py —— 日志配置：集中管理"日志怎么打印"

import logging

def setup_logging() -> None:
    """配置全局日志格式，程序启动时调用一次。"""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("jieba").setLevel(logging.WARNING)


    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )