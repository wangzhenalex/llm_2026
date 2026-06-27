# from llama_index.llms.openai import OpenAI
#
# llm = OpenAI(model="gpt-4o-mini")   # 或 gpt-4o 等
# response = llm.complete("你的问题")

# OpenAILike  通配调用   兼容所有模型   精细化 没有那么好
# import os
# from dotenv import load_dotenv
# from llama_index.llms.openai_like import OpenAILike
#
# load_dotenv()
#
# llm = OpenAILike(
#     model="qwen3.5-plus",
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
#     api_base=os.getenv("DASHSCOPE_BASE_URL"),
#     # is_chat_model=True,   # 是否是 Chat Model
# )
#
# print(llm.complete('你好'))


# import os
# from dotenv import load_dotenv
# from llama_index.llms.openai_like import OpenAILike
#
# load_dotenv()
#
# llm = OpenAILike(
#     model="qwen2.5:7b",
#     api_key='111111',
#     api_base='http://localhost:11434/v1',
#     # is_chat_model=True,   # 是否是 Chat Model
# )
#
# print(llm.complete('你好'))


# pip install llama-index-llms-dashscope
# import os
# from dotenv import load_dotenv
# load_dotenv()
# from llama_index.llms.dashscope import DashScope
#
# llm = DashScope(
#     model_name='qwen-max',
#     api_key=os.getenv('DASHSCOPE_API_KEY')
# )
#
# print(llm.complete('你好'))

import os
import time

from dotenv import load_dotenv
load_dotenv()
from llama_index.llms.ollama import Ollama

# 电脑配置
llm = Ollama(
    model="deepseek-r1:1.5b",
    request_timeout=60
)
# 调用print   __str__   输出的是纯文本内容
# complete
# print(llm.complete('你好').model_dump_json(indent=2))

# complete 流式输出
# res = llm.stream_complete('你好')
# # print(res)
# for i in res:
#     # print(type(i))
#     # print(repr((i)))
#     time.sleep(0.3)
#     print(i.delta, end='', flush=True)

from llama_index.core.llms import ChatMessage


mesg = [
    ChatMessage(role='user', content='你好')
]

res = llm.chat(mesg)
print(res.model_dump_json(indent=2))
# print(repr(res))

res = llm.stream_chat(mesg)
for i in res:
    print(repr(i))
    # print(i)
    # print(i.delta, end='', flush=True)



