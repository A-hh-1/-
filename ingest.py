from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from config import (
    PDF_DIR,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    get_embedding_device,
    ensure_paths,
)


def load_documents(pdf_dir: Path) -> List:
    """加载目录下所有 PDF 文档。"""
    if not pdf_dir.exists():
        raise FileNotFoundError(
            f"PDF 目录不存在: {pdf_dir}\n"
            "请选择其一：\n"
            "1) 设置环境变量 PDF_DIR 指向你的 PDF 文件夹，例如：\n"
            "   $env:PDF_DIR=\"C:\\你的实际路径\\警务知识PDF文件夹\"\n"
            "2) 在项目下创建 data/pdfs 目录并放入 PDF 文件"
        )

    # 使用 DirectoryLoader + PyPDFLoader 递归加载 PDF
    loader = DirectoryLoader(
        str(pdf_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()
    return docs


def split_documents(documents: List) -> List:
    """将文档切分成小块。"""
    # 根据中文法律文本特点，适当调大 chunk_size，避免条文被拆得太碎
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    return text_splitter.split_documents(documents)


def build_vector_store(chunks: List) -> None:
    """创建 / 更新 Chroma 向量库并持久化。"""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": get_embedding_device()},
        encode_kwargs={"normalize_embeddings": True},
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def main() -> None:
    ensure_paths()

    print(f"从目录加载 PDF: {PDF_DIR}")
    docs = load_documents(PDF_DIR)
    print(f"共加载文档数: {len(docs)}")

    print("开始切分文档...")
    chunks = split_documents(docs)
    print(f"切分后文档块数: {len(chunks)}")

    print("开始构建向量库并持久化到磁盘...")
    build_vector_store(chunks)

    print("向量库构建完成。")


if __name__ == "__main__":
    main()

