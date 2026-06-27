from llama_index.core import PromptTemplate
from llama_index.llms.ollama import Ollama


# 定义普通文本模板
# simple_template = PromptTemplate(
#     """你是一个严谨的技术专家，请用专业且易懂的语言回答以下问题：
#
#     问题：{user_query}
#
#     请用中文回答，并分点说明：
#     """
# )
# user_pro = simple_template.format()
# print(user_pro)

# llm = Ollama(
#     model='qwen2.5:7b',
#     request_timeout=60
# )
#
# print(llm.complete(user_pro))


# 聊天提示词模版
from llama_index.core import ChatPromptTemplate
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.dashscope import DashScope
import os
from dotenv import load_dotenv

load_dotenv()

llm = DashScope(
    model_name='qwen-max',
    api_key=os.getenv('DASHSCOPE_API_KEY')
)

chat_prompt_template = ChatPromptTemplate(
    message_templates=[
        # System 消息（系统角色设定）
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="你是一个严谨、专业且友好的中文AI技术助手。请只基于用户提供的信息回答问题，不要编造内容。"
        ),
        # User 消息（用户输入）
        ChatMessage(
            role=MessageRole.USER,
            content="用户问题：{query_str}\n\n请用中文回答："
        ),
    ]
)
# format
chat_prompt = chat_prompt_template.format(query_str='请介绍一下python')
print(chat_prompt)
res = llm.complete(chat_prompt)
print(res)

# format_messages
chat_prompt1 = chat_prompt_template.format_messages(query_str='请介绍一下python')
print(chat_prompt1)
res1 = llm.chat(chat_prompt1)
print(res1)