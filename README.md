## 法律知识问答机器人（RAG + LangChain）

基于 Python + LangChain + Chroma + m3e 中文向量模型 + Streamlit 的法律知识问答机器人。

知识库来源为本地 PDF 文档目录，可通过环境变量 `PDF_DIR` 指定，否则默认使用项目内的 `data/pdfs`。

### 一、项目结构规划

- **`config.py`**：全局配置（PDF 目录、向量库目录、嵌入模型、LLM 模型、统一的“未找到依据”文案等）。
- **`ingest.py`**：数据导入脚本，负责：
  - 加载指定目录下的全部 PDF 文档
  - 使用 `RecursiveCharacterTextSplitter` 切分文本
  - 使用 m3e 中文 Embedding 模型向量化
  - 构建并持久化 Chroma 向量数据库
- **`rag_chain.py`**：RAG 核心链：
  - 加载 Chroma 向量库
  - 基于 m3e Embedding 做相似度检索
  - 对检索结果进行简单“门控”（无结果或相关度过低时，直接返回“未找到依据”）
  - 构建 LangChain RAG 流程：`检索 -> 组装上下文 -> Prompt 大模型 -> 返回答案`
- **`app.py`**：Streamlit Web 聊天界面：
  - 聊天式交互（类似 ChatGPT）
  - 发送问题 -> 调用 RAG 链 -> 展示答案
  - 保留对话历史
- **`requirements.txt`**：项目依赖。

### 二、安装依赖

建议使用虚拟环境（以 Windows + PowerShell 为例）：

```bash
cd d:\数据\my_fist_ai_app\law-rag-assistant

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

> 如遇到 `torch` 或 `sentence-transformers` 下载较慢，可考虑配置国内镜像源，或提前离线安装。

### 三、环境变量配置

本示例使用 **讯飞星火大模型**。需从 [讯飞开放平台](https://console.xfyun.cn/services/bm3) 获取 `app_id`、`api_key`、`api_secret`。

在 PowerShell 中设置：

```powershell
$env:IFLYTEK_SPARK_APP_ID="你的_app_id"
$env:IFLYTEK_SPARK_API_KEY="你的_api_key"
$env:IFLYTEK_SPARK_API_SECRET="你的_api_secret"
```

可选：指定星火模型版本（默认 `generalv3.5`，对应星火 3.5）：

```powershell
$env:IFLYTEK_SPARK_LLM_DOMAIN="generalv3.5"
```

### 四、常见问题

- **页面打不开或首次对话卡住**：本项目默认使用 `HF_ENDPOINT=https://hf-mirror.com` 加速 HuggingFace 模型下载。若仍有网络问题，可提前运行 `python ingest.py` 完成向量库构建，确保 m3e 模型已缓存。
- **初始化失败**：请确认已设置讯飞星火三个环境变量，且已执行 `python ingest.py` 构建向量库。
- **加载较慢**：可设置 `EMBEDDING_MODEL=moka-ai/m3e-small` 使用更小模型（约快 3–4 倍），换模型后需重新运行 `python ingest.py`。

### 五、构建向量知识库

首次运行前，需要先把本地 PDF 文档向量化并存入 Chroma：

```bash
python ingest.py
```

执行完成后，会在项目下生成 `chroma_db` 目录，里面是持久化的向量数据库。

### 六、启动 Web 问答界面

```bash
streamlit run app.py
```

浏览器中打开提示的网址（一般是 `http://localhost:8501`），即可看到一个聊天机器人界面。

### 七、RAG 流程说明

1. **加载文档并切分**
   - 使用 `DirectoryLoader + PyPDFLoader` 递归加载指定目录下的 PDF。
   - 使用 `RecursiveCharacterTextSplitter` 以约 800 字为一个 chunk，重叠 150 字，尽量保持法律条文语义完整。
2. **向量化与存储**
   - 使用 `moka-ai/m3e-base` 作为中文 Embedding 模型。
   - 利用 `Chroma` 作为本地向量数据库，并持久化到 `chroma_db`。
3. **检索**
   - 用户提问时，对问题做 Embedding，在向量库中做相似度检索，取前 `k` 个片段。
   - 对相似度评分做简单阈值过滤，若全部低于阈值，视为“无可靠依据”。
4. **生成回答**
   - 若无可靠检索结果：直接返回固定答案：`当前知识库中未找到相关法律依据`。
   - 若检索到内容：将问题 + 片段上下文一起输入大模型，模型被明确约束：**只能依据提供的文本回答，不能捏造法条**。

### 八、严格的“不捏造”逻辑

- 逻辑上：
  - 如果检索阶段返回空结果，或者全部相似度低于阈值，RAG 链不会调用大模型，直接返回固定文案。
- 提示词上：
  - 在 `rag_chain.py` 的 system prompt 中明确指出：如果检索结果不足以支撑答案，必须回答：
    - `当前知识库中未找到相关法律依据`
  - 并明确 **禁止编造法律条文**。

### 九、你可以如何继续扩展

- 换用其他大模型，只需在 `rag_chain.py` 中替换 `ChatSparkLLM` 为其他 LangChain LLM。
- 在回答中增加“来源列表”展示（条文出处 + 页码）。
- 给界面增加“重新构建向量库”按钮，方便更新知识库。
- 针对不同业务（刑事、行政、治安、办案流程等）建立多套向量库，并在界面上选择。

