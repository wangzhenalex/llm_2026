from llama_index.core import PromptTemplate, StorageContext, load_index_from_storage
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondenseQuestionChatEngine

from base_llm import embed_model, llm

custom_prompt = PromptTemplate(
    """
    根据以下人类与助手之间的对话记录，以及人类提出的后续问题，
    请将该后续问题改写为一个完整的、自包含的问题，使其能够在没有对话上下文的情况下也能被准确理解。

    <对话历史>
    {chat_history}

    <后续问题>
    {question}

    <完整问题>
    """
)

# 创建历史记录存储空间   默认存内存当中
chat_history = ChatMemoryBuffer.from_defaults(token_limit=1500)
# 构建历史消息
custom_chat_history = [
    ChatMessage(
        role=MessageRole.USER,
        content="萧炎斗之力是多少段？",
    ),
    ChatMessage(role=MessageRole.ASSISTANT,
                content="根据文档中的信息，萧炎的斗之力是三段。这在第一章中明确提到：“斗之力，三段！”并且还描述了他在测验魔石碑上看到这个结果时的情景。"),
]

new_storage_context = StorageContext.from_defaults(persist_dir="test")
# 加载索引
index = load_index_from_storage(new_storage_context, embed_model=embed_model)
# 创建 查询引擎
query_engine = index.as_query_engine(similarity_top_k=10, llm=llm)

chat_engine = CondenseQuestionChatEngine.from_defaults(
    query_engine=query_engine,
    condense_question_prompt=custom_prompt,
    chat_history=custom_chat_history,
    verbose=True,
    llm=llm
)

# 普通输出
print(chat_engine.chat("萧薰儿的斗之力是多少？比他高多少？"))
# 流式输出
streaming_response = chat_engine.stream_chat("萧薰儿的斗之力是多少？比他高多少？？")
streaming_response.print_response_stream()




