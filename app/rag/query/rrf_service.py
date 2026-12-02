from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import NODE_RRF_K, NODE_RRF_LIMIT_TOPK
from app.shared.runtime.logger import logger


def get_data_and_validates(state: QueryGraphState):
    embedding_chunks = state.get("embedding_chunks", [])
    hyde_embedding_chunks = state.get("hyde_embedding_chunks", [])
    if not embedding_chunks or not hyde_embedding_chunks:
        logger.error(f"embedding_chunks或者hyde_embedding_chunks数据为空,业务无法继续进行,提前终止!")
        raise ValueError(f"embedding_chunks或者hyde_embedding_chunks数据为空,业务无法继续进行,提前终止!")
    return embedding_chunks, hyde_embedding_chunks


def use_by_rrf(rrf_list, top: int = NODE_RRF_LIMIT_TOPK, k: int = NODE_RRF_K):
    score_dict: dict[str, float] = {}  # chunk_id,0.56
    chunk_dict: dict[str, dict] = {}  # chunk_id,chunk[去重复]

    for weight, current_chunks_list in rrf_list:
        for rank, chunk in enumerate(current_chunks_list, start=1):  # chunk => {chunk_id,title,content,item_name,score,...,}
            score_dict[chunk.get('chunk_id')] = score_dict.get(chunk.get("chunk_id"), 0.0) + weight * (1 / (k + rank))
            chunk_dict.setdefault(chunk.get('chunk_id'), chunk)

    chunk_list = []
    for chunk_id, score in score_dict.items():
        chunk = chunk_dict.get(chunk_id)
        chunk['score'] = score  # milvus打的分替换为rrf打得分
        chunk_list.append(chunk)

    chunk_list.sort(key=lambda x: x.get("score", 0), reverse=True)
    rrf_chunks = chunk_list[:top]
    return rrf_chunks


def fuse_by_rrf(state: QueryGraphState) -> QueryGraphState:
    """
    RRF 融合服务：
    1. 合并来自不同检索源的文档列表
    2. 应用 RRF 算法消除分数差异
    3. 给出综合排名最高的文档列表（Top 10）
    4. 回写 rrf_chunks
    """
    # 1.获取并且校验参数（state ）embedding_chunks hyde_embedding_chunks
    embedding_chunks, hyde_embedding_chunks = get_data_and_validates(state)
    # 2. 封装数据结构 -> list -> [（ 权重,list -> 有顺序 -> 向量数据库查询 -> 分高）,（权重,list）]
    rrf_list = [(1.0, embedding_chunks), (1.0, hyde_embedding_chunks)]
    rrf_chunks = use_by_rrf(rrf_list)
    state['rrf_chunks'] = rrf_chunks
    return state
