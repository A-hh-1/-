import streamlit as st
import threading

from config import NO_CONTEXT_ANSWER


def init_session():
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "rag_chain" not in st.session_state:
        st.session_state["rag_chain"] = None
    if "init_error" not in st.session_state:
        st.session_state["init_error"] = None
    if "bg_load_started" not in st.session_state:
        st.session_state["bg_load_started"] = False


_load_lock = threading.Lock()


def _bg_load_chain():
    """后台线程：预加载 RAG 链，不阻塞页面。"""
    if not _load_lock.acquire(blocking=False):
        return
    try:
        from rag_chain import build_rag_chain
        chain = build_rag_chain()
        st.session_state["rag_chain"] = chain
        st.session_state["init_error"] = None
    except Exception as e:
        st.session_state["init_error"] = str(e)
        st.session_state["bg_load_started"] = False  # 允许重试
    finally:
        _load_lock.release()


def start_background_load():
    """页面打开时自动在后台加载模型，用户无需点击预加载。"""
    if st.session_state["rag_chain"] is not None or st.session_state["bg_load_started"]:
        return
    st.session_state["bg_load_started"] = True
    t = threading.Thread(target=_bg_load_chain, daemon=True)
    t.start()


def get_rag_chain():
    """获取 RAG 链；若后台未完成则同步构建。"""
    if st.session_state["rag_chain"] is not None:
        return st.session_state["rag_chain"], None
    with _load_lock:
        if st.session_state["rag_chain"] is not None:
            return st.session_state["rag_chain"], None
        try:
            from rag_chain import build_rag_chain
            chain = build_rag_chain()
            st.session_state["rag_chain"] = chain
            return chain, None
        except Exception as e:
            return None, str(e)


def main():
    st.set_page_config(page_title="法律知识问答机器人（RAG）", page_icon="⚖️")
    st.title("法律知识问答机器人（RAG）")
    st.caption("基于本地法律 PDF 文档 + 向量检索 + 讯飞星火的法律问答助手。")

    init_session()
    start_background_load()  # 打开页面即后台加载，无需手动预加载

    with st.sidebar:
        st.header("说明")
        st.markdown(
            "- **知识库来源**：本地 PDF 文档（可通过环境变量 PDF_DIR 指定）\n"
            "- **大模型**：讯飞星火（需设置 IFLYTEK_SPARK_APP_ID / API_KEY / API_SECRET，需手动填写 key）\n"
            "- **检索方式**：Chroma + m3e 中文向量\n"
            "- **回答规则**：\n"
            f"  - 若检索不到相关内容，将回答：**{NO_CONTEXT_ANSWER}**\n"
            "  - 禁止捏造法律条文，仅依据检索结果作答\n"
        )
        st.divider()
        rag = st.session_state.get("rag_chain")
        if rag is not None:
            st.success("✅ 模型已就绪")
        elif st.session_state.get("bg_load_started"):
            st.info("⏳ 后台加载中… 可先输入问题，加载完成后自动回答")

    # 展示历史对话
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 构造多轮对话历史（不包含当前输入），用于多轮问答省略、指代解析
    def build_history_str() -> str:
        lines = []
        # 只取最近若干轮，避免 prompt 过长
        for msg in st.session_state["messages"][-10:]:
            role = "用户" if msg["role"] == "user" else "助手"
            lines.append(f"{role}：{msg['content']}")
        return "\n".join(lines)

    # 输入区域
    user_input = st.chat_input("请输入你的法律问题，例如：'行政处罚的时效是多久？'")
    if user_input:
        # 先记录用户消息
        st.session_state["messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            rag, err = get_rag_chain()
            if err:
                st.error(f"初始化失败，请检查配置：{err}")
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": f"[初始化失败] {err}",
                })
            else:
                try:
                    history_str = build_history_str()
                    with st.spinner("正在检索法律条文并生成回答..."):
                        res = rag.invoke({"question": user_input, "history": history_str})
                        answer = res["answer"]
                    st.markdown(answer)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"回答生成失败：{e}")
                    st.session_state["messages"].append({
                        "role": "assistant",
                        "content": f"[错误] {e}",
                    })


if __name__ == "__main__":
    main()

