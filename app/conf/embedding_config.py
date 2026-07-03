# 导入核心依赖：数据类、环境变量读取、路径处理
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

# 提前加载.env配置文件（保持和原代码一致，只需执行一次）
load_dotenv()


def _resolve_model_name(local_path: str | None, repo_name: str | None, default_repo: str) -> str:
    """
    优先使用真实存在的本地模型目录；如果.env里是其他机器的路径，则回退到模型仓库名。
    这样同一份.env从Windows拷到Mac/Linux时，不会把无效路径传给模型加载器。
    """
    if local_path:
        path = Path(local_path).expanduser()
        if path.exists():
            return str(path)
    return repo_name or default_repo

# 定义Embedding配置（适配BGE-M3的所有配置，类名embedding_config）
@dataclass
class EmbeddingConfig:
    bge_m3_path: str  # 本地模型路径
    bge_m3: str       # 模型仓库标识
    bge_device: str   # 运行设备(cuda:0/cpu)
    bge_fp16: bool    # 是否开启半精度（1=True/0=False）

# 实例化配置对象，和原代码lm_config风格保持一致
embedding_config = EmbeddingConfig(
    bge_m3_path=_resolve_model_name(os.getenv("BGE_M3_PATH"), os.getenv("BGE_M3"), "BAAI/bge-m3"),
    bge_m3=os.getenv("BGE_M3"),
    bge_device=os.getenv("BGE_DEVICE"),
    # 特殊处理：将.env中的1/0转为布尔值，兼容常见的数字/字符串格式
    bge_fp16=os.getenv("BGE_FP16") in ("1", "True", "true", 1)
)
