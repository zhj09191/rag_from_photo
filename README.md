# RAG Demo (根据你提供的流程图搭建)

这个工程按 4 步实现了一个可运行的 RAG 基线：

1. 数据准备：读取 `txt/csv/pdf/docx/xlsx`
2. 文本切分（Chunking）：按窗口切片并保留来源信息
3. 向量数据库：`sentence-transformers` + `FAISS`
4. 检索增强生成：检索 top-k 上下文，再给 LLM 生成答案；附带 Streamlit 页面

## 目录结构

- `data/` 放原始文档
- `index/` 存储 FAISS 索引和元数据
- `src/` 核心代码
- `build_index.py` 构建索引
- `query_cli.py` 命令行问答
- `app_streamlit.py` Web 问答

## 安装依赖

```bash
pip install -r requirements.txt
```

## 1) 准备文档

把文档放到 `data/`，支持：
- `.txt`
- `.csv`
- `.pdf`
- `.docx`
- `.xlsx`

可选：自动抓取网页并写入 `data/`（保存为 txt）：

```bash
python crawl_to_data.py --url "https://example.com" --recursive --max_pages 20 --max_depth 1
```

抓取后直接重建索引即可。

## 2) 构建向量索引

```bash
python build_index.py --data_dir data --index_dir index --embedding_model shibing624/text2vec-base-chinese
```

你也可以换成图中常见模型，例如：
- `BAAI/bge-large-zh-v1.5`
- `moka-ai/m3e-base`

## 3) 命令行问答

仅检索（不调用生成模型）：

```bash
python query_cli.py --index_dir index --embedding_model shibing624/text2vec-base-chinese --question "RAG 是什么？"
```

加本地生成模型：

```bash
python query_cli.py --index_dir index --embedding_model shibing624/text2vec-base-chinese --question "RAG 是什么？" --llm_model Qwen/Qwen2.5-1.5B-Instruct
```

## 4) 启动 Web 页面

```bash
streamlit run app_streamlit.py
```

页面参数可配置：embedding 模型、top-k、是否加载 LLM。

## 说明

- 默认向量库使用 FAISS（本地、轻量，适合教学与原型）。
- 如果你要换成 Chroma/Milvus，可以在 `src/vector_store.py` 的接口层替换实现。
- 若机器资源有限，建议先用“仅检索模式”验证效果，再启用本地 LLM。
