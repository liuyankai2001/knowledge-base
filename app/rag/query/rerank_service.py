from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import RERANK_MAX_INPUT_TOKENS, RERANK_SUMMARY_CHAR_RATIO, RERANK_MIN_SUMMARY_CHARS, \
    RERANK_MAX_TOPK, RERANK_MIN_TOPK, RERANK_GAP_ABS, RERANK_GAP_RATIO
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger
from app.infra.llm.providers import llm_providers


def get_data_and_validates(state: QueryGraphState):
    rewritten_query = state.get("rewritten_query")
    rrf_chunks = state.get("rrf_chunks", [])
    web_search_docs = state.get("web_search_docs", [])
    if not rewritten_query or not rrf_chunks or not web_search_docs:
        logger.error(f"rewritten_query,rrf_chunks,web_search_docs可能为空,业务无法继续进行,提前终止!")
        raise ValueError(f"rewritten_query,rrf_chunks,web_search_docs可能为空,业务无法继续进行,提前终止!")
    return rewritten_query, rrf_chunks, web_search_docs


def deal_rrf_and_web_result(rrf_chunks, web_search_docs):
    reranker_docs = []

    for chunk in rrf_chunks:
        reranker_docs.append({
            "chunk_id": chunk.get("chunk_id"),
            "text": chunk.get("content"),
            "title": chunk.get("title"),
            "score": 0,
            "type": "milvus",
            "url": None
        })
    for doc in web_search_docs:
        reranker_docs.append({
            "chunk_id": None,
            "text": doc.get("snippet"),
            "title": doc.get("title"),
            "score": 0,
            "type": "web",
            "url": doc.get("url")
        })

    return reranker_docs


def create_question_answer_pair_list(rewritten_query, reranker_docs):
    question_answer_pair_list = []
    # 1.获取rewritten_query并且计算token数量
    reranker_model = llm_providers.reranker_model()
    tokenizer = reranker_model.tokenizer
    rewritten_query_tokens_list = tokenizer.encode(rewritten_query,
                                                   add_special_tokens=False)  # 只需要算字符占有token列表，不用考虑前后的特殊标识
    rewritten_query_tokens_len = len(rewritten_query_tokens_list)
    # 2. 循环reranker_docs获取每个text答案
    for doc in reranker_docs:
        # 3.答案的长度判读
        answer = doc.get("text")
        answer_token_len = len(tokenizer.encode(answer, add_special_tokens=False))

        # 4。超长了调用模型进行压缩
        if rewritten_query_tokens_len + answer_token_len + 4 > RERANK_MAX_INPUT_TOKENS:
            limit = max(RERANK_MIN_SUMMARY_CHARS,
                        int((RERANK_MAX_INPUT_TOKENS - 4 - rewritten_query_tokens_len) / RERANK_SUMMARY_CHAR_RATIO))
            # 加载提示词
            rerank_text_refine_str = load_prompt("rerank_text_refine", question=rewritten_query, answer=answer,
                                                 limit=limit)
            # 封装message
            messages = [HumanMessage(content=rerank_text_refine_str)]
            # 封装调用链
            chains = llm_providers.chat() | StrOutputParser()
            # 执行获取结果
            answer = chains.invoke(messages)

        # 5. 没超长直接复制
        question_answer_pair_list.append([rewritten_query, answer])
    # 6. 返回结果
    return question_answer_pair_list


def use_reranker_deal_score(question_answer_pair_list, reranker_docs):
    # 1.调用reranker打分
    reranker_model = llm_providers.reranker_model()
    score_list = reranker_model.compute_score(question_answer_pair_list, normalize=True)
    # 2、同步遍历reranker_docs赋值
    for score, doc in zip(score_list, reranker_docs):
        doc['score'] = score
    # 3，倒序排序
    reranker_docs.sort(key=lambda x: x.get('score', 0), reverse=True)


def dyn_limit_reranker_docs(reranker_docs):
    top_max: int = RERANK_MAX_TOPK
    top_min: int = RERANK_MIN_TOPK
    gap_abs: float = RERANK_GAP_ABS
    gap_ratio: float = RERANK_GAP_RATIO
    # 准备topk,动态截取
    # 情况1: max > len -> max = len
    top_max = min(top_max, len(reranker_docs))

    topk: int = top_max
    # 情况2: min > max 正常 min 小于 max ! max = len
    if top_max > top_min:
        for pre_index in range(top_min - 1, top_max - 1):
            # 获取pre_index对应前置分数
            pre_score = reranker_docs[pre_index].get("score", 0.0)
            # 获取next_index对应后置分数
            next_score = reranker_docs[pre_index + 1].get("score", 0.0)
            abs_score = pre_score - next_score
            ratio = abs_score / pre_score
            if abs_score > gap_abs or ratio > gap_ratio:
                # 出现了断崖
                # 就可以截取到前置指针的位置
                topk = pre_index + 1
                break
        # 获取到topk
    final_reranker_docs = reranker_docs[:topk]
    return final_reranker_docs


def rerank_documents(state: QueryGraphState) -> QueryGraphState:
    """
    重排序服务：
    1. 合并 RRF 和 Web Search 的文档
    2. 使用 BGE Reranker 模型计算相关性得分
    3. 根据得分动态截断，智能截取 TopK
    4. 回写 reranked_docs
    """
    # 1.获取并且校验参数（state） rewritten_query rrf_chunks web_search_docs
    rewritten_query, rrf_chunks, web_search_docs = get_data_and_validates(state)
    # 2.数据格式化处理
    reranker_docs = deal_rrf_and_web_result(rrf_chunks, web_search_docs)
    # 3. 组装问题和答案的列表（rewritten_query,reranker_list） -> question_answer_pair_list [[],[],[]]
    question_answer_pair_list: list[list[str]] = create_question_answer_pair_list(rewritten_query, reranker_docs)
    # 4.打分+排序
    logger.info(f"排序和打分之前的数据:{reranker_docs}")
    use_reranker_deal_score(question_answer_pair_list, reranker_docs)
    logger.info(f"排序和打分之后的数据:{reranker_docs}")
    # 5.动态截取数据
    reranker_docs = dyn_limit_reranker_docs(reranker_docs)
    # 6.更新state
    state["reranked_docs"] = reranker_docs
    return state
