import os
from pathlib import Path

from dotenv import load_dotenv

# 根目录（当前项目目录）
BASE_DIR = Path(__file__).resolve().parent

# 先加载项目根目录下的 .env（如果存在）
load_dotenv(dotenv_path=BASE_DIR / ".env")

# 默认使用 HuggingFace 镜像（国内网络友好），避免连接 huggingface.co 超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# PDF 法律文档所在目录
# 优先从环境变量 PDF_DIR 读取；否则使用项目内的 data/pdfs 目录
_PDF_DIR_STR = os.getenv("PDF_DIR", "")
PDF_DIR = Path(_PDF_DIR_STR) if _PDF_DIR_STR else BASE_DIR / "data" / "pdfs"

# Chroma 持久化目录
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"

# 嵌入模型：m3e-small 加载更快，m3e-base 效果更好。换模型后需重新运行 ingest.py
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "moka-ai/m3e-base")

# 讯飞星火大模型配置
# 从 https://console.xfyun.cn/services/bm3 获取 app_id、api_key、api_secret
SPARK_APP_ID = os.getenv("IFLYTEK_SPARK_APP_ID", "")
SPARK_API_KEY = os.getenv("IFLYTEK_SPARK_API_KEY", "")
SPARK_API_SECRET = os.getenv("IFLYTEK_SPARK_API_SECRET", "")
# 星火模型域名，如 generalv3.5（默认）、generalv3、generalv2 等
SPARK_LLM_DOMAIN = os.getenv("IFLYTEK_SPARK_LLM_DOMAIN", "generalv3.5")

# 当知识库检索不到内容时的固定回复
NO_CONTEXT_ANSWER = "当前知识库中未找到相关法律依据"


def get_embedding_device() -> str:
    """优先使用 GPU 以加快推理。"""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def ensure_paths() -> None:
    """确保关键目录存在。"""
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

