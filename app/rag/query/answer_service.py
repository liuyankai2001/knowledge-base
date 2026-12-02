import re

from langchain_core.messages import HumanMessage

from app.infra.llm.providers import llm_providers
from app.infra.persistence.history_repository import history_repository
from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import SUPPORTED_IMAGE_EXTENSIONS
from app.rag.query.rerank_service import rerank_documents
from app.shared.runtime.load_prompt import load_prompt
from app.shared.utils.task_utils import add_done_task,add_running_task,push_to_session
from app.shared.utils.sse_utils import SSEEvent
from app.shared.runtime.logger import logger
import time
import sys


def state_exists_answer(state:QueryGraphState)->bool:
    # 1.判断是否存在
    answer = state.get("answer")
    if not answer:
        # 没有
        # item_name 确定，正常流程
        logger.info(f"answer内容为空，业务正常进行查询的!跳入回答环节!")
        return False
    # 2.存在，判断是不是流式
    is_stream = state.get("is_stream",False)
    if is_stream: # 是流式 现在就要结果给推送队列中
        push_to_session(state.get("session_id"),SSEEvent.DELTA,{"delta":answer})

    logger.info(f"answer内容不为空，前期没有识别出item_name,提前给与回答!")
    return True


def load_answer_prompt(state:QueryGraphState)->str:
    """ 加载提示词，用于模型润色answer回答 """
    question = state.get("rewritten_query")
    reranked_docs = state.get("reranked_docs")
    context = ""
    for index,doc in enumerate(reranked_docs,start=1):
        context += (f"第{index}部分，标题:{doc.get('title')},来源:{'网络搜索' if doc.get('type')=='web' else '向量库'},"
                    f"置信度：{doc.get('score')},内容:{doc.get('text')}\n")

    item_names = f"{','.join(state.get('item_names',[]))}"
    history_text = ""
    message_list = history_repository.list_recent(state.get("session_id"),limit=6)
    if not message_list or len(message_list) == 0:
        logger.warning(f"当前会话:{state.get('session_id')}没有历史对话记录!提前跳出,history_text未空!")
        history_text = "无对话记录"
    else:
        final_message_list = [
            item
            for item in message_list if len(item.get("item_names",[])) > 0
        ]
        if not final_message_list or len(final_message_list) == 0:
            logger.warning(f"当前会话:{state.get('session_id')}没有有效的历史对话记录!提前跳出,history_text未空!")
            history_text = "无有效对话记录"

        else:
            # 拼接histor_text
            for index,item in enumerate(final_message_list,start=1):
                history_text += (
                    f"序号:{index},{'提问:' if item.get('role') == 'user' else '回答:'}"
                    f"{item.get('rewritten_query') if item.get('role') == 'user' else item.get('text')[:50]},"
                    f"关联主体: {','.join(item.get('item_names'))}\n"
                )
    answer_out_str = load_prompt("answer_out",question=question,context=context,item_names=item_names,history=history_text)
    return answer_out_str


def call_llm_deal_answer(state:QueryGraphState, answer_prompt_text:str):
    """ 处理answer """
    is_stream = state.get("is_stream",False)
    answer = ""
    # 准备模型
    llm_client = llm_providers.chat()
    messages = [HumanMessage(answer_prompt_text)]
    if is_stream: # 流式
        stream = llm_client.stream(messages)
        for chunk in stream:
            # chunk.content
            push_to_session(state.get("session_id"),SSEEvent.DELTA,{'delta':chunk.content})
            answer += chunk.content
    else: # 非流式
        response = llm_client.invoke(messages)
        answer = response.content
    state['answer'] = answer


def extract_text_image_url(state:QueryGraphState):
    """ 处理图片 """
    # 获取reranked_docs text url
    reranked_docs = state.get("reranked_docs")
    # 定义正则规则
    image_re = re.compile(r"\!\[.*?\]\((.*?)\)")
    image_urls = []
    # 循环出来每个doc url | text
    for doc in reranked_docs:
        url:str = doc.get("url")
        text:str = doc.get("text")
        if url and url.endswith(SUPPORTED_IMAGE_EXTENSIONS):
            image_urls.append(url)
        url_list = image_re.findall(text)
        if url_list:
            image_urls.extend(url_list)
    state['image_urls'] = image_urls


def save_answer_message_history(state:QueryGraphState):
    history_repository.save_message(
        session_id=state.get("session_id"),
        role="assistant",
        text=state.get("answer"),
        rewritten_query=state.get("rewritten_query"),
        item_names=state.get("item_names",[]),
        image_urls=state.get("image_urls",[])
    )


def generate_answer(state: QueryGraphState) -> QueryGraphState:
    """
    答案生成服务：
    1. 检查前置答案（如有追问或拒绝回答，直接输出）
    2. 构建 Prompt（用户问题 + 历史对话 + TopK 文档）
    3. 调用 LLM 生成最终答案（支持流式推送）
    4. 从引用文档中提取图片 URL
    5. 写入 MongoDB 历史记录
    6. 回写 answer 和 image_urls
    """
    ""
    # 1.state中是否存在answer -> 可以返回字符串了
    has_answer:bool = state_exists_answer(state)
    # 2.判断不存在
    if not has_answer: # 没有answer,模型润色answer，提取image_urls
        answer_prompt_text:str = load_answer_prompt(state)
        # 调用lm模型处理answer字符串的问题
        call_llm_deal_answer(state,answer_prompt_text)
        # 使用正则或者图片url匹配获取image_urls
        extract_text_image_url(state)

    save_answer_message_history(state)
    return state