import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from app.core.logger import logger


load_dotenv()


def _is_truthy(value: Optional[str]) -> bool:
    """统一解析 .env 中的布尔开关，避免大小写差异导致配置不生效。"""
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def configure_langsmith(service_name: str) -> bool:
    """
    根据 .env 配置启用 LangSmith tracing。

    LangChain/LangGraph 会读取环境变量自动上报 trace；这里做两件事：
    1. 兼容 LANGSMITH_* 和 LANGCHAIN_* 两套变量名。
    2. 在没有 API Key 时安全降级，不影响本地服务启动。
    """
    enabled = _is_truthy(os.getenv("LANGSMITH_ENABLED")) or _is_truthy(os.getenv("LANGCHAIN_TRACING_V2"))
    if not enabled:
        logger.info(f"LangSmith tracing 未启用：{service_name}")
        return False

    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        logger.warning(f"LangSmith tracing 已开启但缺少 API Key：{service_name}")
        return False

    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "pythonproject16"
    endpoint = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT")

    # LangChain 仍广泛识别 LANGCHAIN_*；LangSmith 新变量名也一起补齐。
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGSMITH_PROJECT"] = project
    if endpoint:
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

    logger.info(f"LangSmith tracing 已启用：service={service_name}, project={project}")
    return True


def make_langsmith_run_config(
    run_name: str,
    *,
    workflow: str,
    session_id: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    生成传给 LangGraph invoke/stream 的 RunnableConfig。

    run_name/tags/metadata 会展示在 LangSmith 控制台，帮助按业务会话定位 trace。
    """
    metadata: Dict[str, Any] = {"workflow": workflow}
    if session_id:
        metadata["session_id"] = session_id
    if task_id:
        metadata["task_id"] = task_id
    if extra_metadata:
        metadata.update({k: v for k, v in extra_metadata.items() if v is not None})

    tags = ["pythonproject16", workflow]
    return {
        "run_name": run_name,
        "tags": tags,
        "metadata": metadata,
    }
