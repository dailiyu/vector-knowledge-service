# Vector Knowledge Service

企业文档智能知识库问答服务，面向平台规则、FAQ、运营手册、产品资料等非结构化文档场景。项目提供文档导入、向量化入库、多路检索、重排序、流式问答和会话历史能力，可作为 RAG Agent / 工作流式知识库服务的后端基础。

## 功能概览

- 文档导入：支持 PDF / Markdown 上传，后台异步执行解析、图片处理、切分、实体识别、向量化和入库。
- 知识检索：基于 BGE-M3 生成稠密向量和稀疏向量，使用 Milvus 进行混合检索。
- RAG 工作流：使用 LangGraph 编排问题改写、业务主题识别、HyDE 检索、RRF 融合、Rerank 和答案生成。
- 流式问答：FastAPI + SSE 支持大模型回答流式返回。
- 会话管理：使用 MongoDB 保存历史对话，支持多轮上下文。
- 文件存储：使用 MinIO 管理上传文档和图片资源。

## 技术栈

- Python 3.11+
- FastAPI / Uvicorn
- LangGraph / LangChain
- Milvus / MongoDB / MinIO
- BGE-M3 / BGE Reranker
- Docker Compose
- Loguru

## 目录结构

```text
app/
  clients/          # Milvus、MinIO、MongoDB、Neo4j 客户端
  conf/             # 环境配置
  core/             # 日志、Prompt 加载等基础能力
  import_process/   # 文档导入服务和 LangGraph 导入流程
  query_process/    # 查询服务和 LangGraph 问答流程
  lm/               # LLM、Embedding、Reranker 封装
  utils/            # 通用工具
prompts/            # 大模型提示词模板
test/               # 本地验证脚本
docker-compose.*.yml
```

## 本地启动

1. 安装依赖：

```bash
uv sync
```

2. 准备环境变量：

```bash
cp .env.example .env
```

按实际情况填写 `.env` 中的大模型、Milvus、MongoDB、MinIO 等配置。

3. 启动基础服务：

```bash
docker compose -f docker-compose.mongo.yml up -d
docker compose -f docker-compose.milvus.yml up -d
```

4. 启动文档导入服务：

```bash
uv run python -m app.import_process.api.file_import_service
```

默认访问：

- 文档导入页：`http://127.0.0.1:8000/import.html`
- Swagger：`http://127.0.0.1:8000/docs`

5. 启动问答服务：

```bash
uv run python -m app.query_process.api.query_service
```

默认访问：

- 聊天页：`http://127.0.0.1:8001/chat.html`
- 健康检查：`http://127.0.0.1:8001/health`
- Swagger：`http://127.0.0.1:8001/docs`

## Git 提交说明

以下目录属于本地运行数据或大文件资源，默认不提交：

- `.env`
- `.venv/`
- `D:/`
- `doc/`
- `output/`
- `logs/`
- `docker-data/`
- 模型缓存和大文件二进制

如需提供演示数据，建议单独上传到对象存储或使用 Git LFS 管理。

