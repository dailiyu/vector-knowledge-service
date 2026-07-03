from FlagEmbedding import FlagReranker
from app.conf.reranker_config import reranker_config

_reranker_model = None

def get_reranker_model():
    global _reranker_model  
    if _reranker_model is None:
        if not reranker_config.bge_reranker_large:
            # 没有可用本地reranker时交给上游降级，避免本地开发时自动下载大模型阻塞请求。
            raise RuntimeError("未配置可用的本地reranker模型路径，跳过重排序模型加载")
        _reranker_model= FlagReranker(
            model_name_or_path=reranker_config.bge_reranker_large,
            device=reranker_config.bge_reranker_device,
            use_fp16=reranker_config.bge_reranker_fp16
        )
    return _reranker_model
