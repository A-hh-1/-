from typing import List, Dict, Any, Iterator

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatSparkLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

from config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    get_embedding_device,
    SPARK_APP_ID,
    SPARK_API_KEY,
    SPARK_API_SECRET,
    SPARK_LLM_DOMAIN,
    NO_CONTEXT_ANSWER,
)


def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": get_embedding_device()},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectordb = Chroma(
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    return vectordb


def format_docs(docs: List) -> str:
    """将检索到的文档列表格式化为字符串上下文。"""
    formatted = []
    for i, d in enumerate(docs, start=1):
        metadata = d.metadata or {}
        source = metadata.get("source", "未知来源")
        page = metadata.get("page", None)
        source_text = f"{source}"
        if page is not None:
            source_text += f"（第 {page + 1} 页）"
        formatted.append(f"[片段 {i}]\n来源: {source_text}\n内容:\n{d.page_content}")
    return "\n\n".join(formatted)


def build_rag_chain(k: int = 6):
    """构建支持多轮对话的 RAG 链。

    输入格式：
        {
            "question": "当前用户提问",
            "history": "<可选，多轮对话历史拼接字符串>",
        }

    检索不到任何文档时直接返回“未找到相关法律依据”；有文档则全部交给大模型，
    由大模型根据上下文和对话历史判断是否能作答。
    """
    vectordb = get_vector_store()
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    # 讯飞星火大模型
    if not all([SPARK_APP_ID, SPARK_API_KEY, SPARK_API_SECRET]):
        raise ValueError(
            "请设置讯飞星火环境变量：IFLYTEK_SPARK_APP_ID、"
            "IFLYTEK_SPARK_API_KEY、IFLYTEK_SPARK_API_SECRET"
        )

    llm = ChatSparkLLM(
        spark_app_id=SPARK_APP_ID,
        spark_api_key=SPARK_API_KEY,
        spark_api_secret=SPARK_API_SECRET,
        spark_llm_domain=SPARK_LLM_DOMAIN,
        temperature=0.1,
        request_timeout=90,
    )
    streaming_llm = ChatSparkLLM(
        spark_app_id=SPARK_APP_ID,
        spark_api_key=SPARK_API_KEY,
        spark_api_secret=SPARK_API_SECRET,
        spark_llm_domain=SPARK_LLM_DOMAIN,
        temperature=0.1,
        streaming=True,
        request_timeout=90,
    )

    system_prompt = (
        "你是一名专业的中国法律助手，擅长根据提供的法律文本回答问题。\n"
        "你需要结合【对话历史】理解用户当前问题中的省略和指代，"
        "但在给出结论时必须严格依据【检索结果】中的内容。\n"
        "严格遵守以下规则：\n"
        "1. 只能依据给定的【检索结果】中的内容回答。\n"
        "2. 如果【检索结果】与问题无关或内容不足以支撑答案，必须回答："
        f"“{NO_CONTEXT_ANSWER}”。\n"
        "3. 禁止编造、扩展不存在的法律条文或解释。\n"
        "4. 回答时请尽量引用条文原文或接近原文的表述，并保持严谨专业的语气。\n"
        "5. 如能标注来源文件名和页码（若提供），请在答案末尾简要列出。"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "以下是你与用户之前的对话（可能为空）：\n"
                "{history}\n\n"
                "现在的用户问题：{question}\n\n"
                "以下是为你检索到的法律文本片段（可能为空）：\n"
                "{context}\n\n"
                "请根据上述【检索结果】回答“现在的用户问题”。如果没有足够依据，请直接回答："
                f"“{NO_CONTEXT_ANSWER}”。",
            ),
        ]
    )

    def retrieve_and_filter(inputs: Dict[str, Any]) -> Dict[str, Any]:
        """检索 top-k 文档；仅当完全无结果时才标记 no_context。"""
        question = inputs["question"]
        docs_with_scores = vectordb.similarity_search_with_score(question, k=k)

        if not docs_with_scores:
            return {
                "has_context": False,
                "context_docs": [],
                "raw_results": [],
            }

        # 直接使用 top-k 结果，不做相似度截断（交由大模型判断是否足以作答）
        docs = [d for d, _ in docs_with_scores]
        return {
            "has_context": True,
            "context_docs": docs,
            "raw_results": docs_with_scores,
        }

    # 检索部分
    retrieve_chain = RunnableLambda(retrieve_and_filter)

    # 构建完整 RAG 链
    def _prepare_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs["question"]
        history = inputs.get("history", "")
        retrieved = inputs["retrieved"]

        if not retrieved["has_context"]:
            # 直接走“无依据”路径
            return {
                "use_llm": False,
                "question": question,
                "history": history,
                "context": "",
                "context_docs": [],
            }

        ctx = format_docs(retrieved["context_docs"])
        return {
            "use_llm": True,
            "question": question,
            "history": history,
            "context": ctx,
            "context_docs": retrieved["context_docs"],
        }

    def _route_and_answer(inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not inputs["use_llm"]:
            return {
                "answer": NO_CONTEXT_ANSWER,
                "context_docs": [],
            }

        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke(
            {
                "question": inputs["question"],
                "history": inputs.get("history", ""),
                "context": inputs["context"],
            }
        )
        return {
            "answer": answer,
            "context_docs": inputs["context_docs"],
        }

    # 并行结构：先把原始 question / history 保留，再执行检索
    rag = (
        RunnableParallel(
            question=lambda x: x["question"],
            history=lambda x: x.get("history", ""),
            retrieved=retrieve_chain,
        )
        | RunnableLambda(_prepare_inputs)
        | RunnableLambda(_route_and_answer)
    )

    return rag


def answer_question(question: str) -> Dict[str, Any]:
    """对外暴露的简易调用接口。"""
    chain = build_rag_chain()
    return chain.invoke({"question": question})


if __name__ == "__main__":
    while True:
        q = input("请输入法律问题（或输入 q 退出）：").strip()
        if not q or q.lower() == "q":
            break
        res = answer_question(q)
        print("回答：")
        print(res["answer"])
        print("-" * 80)

