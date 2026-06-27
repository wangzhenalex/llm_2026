

# jinja2
from llama_index.core.prompts import RichPromptTemplate

import os
from dotenv import load_dotenv
from llama_index.llms.dashscope import DashScope

load_dotenv()

llm = DashScope(
    model_name='qwen-max',
    api_key=os.getenv('DASHSCOPE_API_KEY')
)


'''
{% chat role='user' %}

{% endchat %}
'''

# 定义 RichPromptTemplate（推荐写法）
qa_template_str = """
    {% chat role="system" %}
        你是一个严格、准确且有帮助的AI助手。
    {% endchat %}

    {% chat role="user" %}
        以下是检索到的上下文信息：
        {{ context_str }}
        用户问题：{{ query_str }}
        请用中文简洁、清晰地回答：
    {% endchat %}
"""

context_str = """
    DeepSeek，全称杭州深度求索人工智能基础技术研究有限公司 [40]。DeepSeek是一家创新型科技公司 [3]，成立于2023年7月17日 [40]，使用数据蒸馏技术 [41]，得到更为精练、有用的数据 [41]。
    由知名私募巨头幻方量化孕育而生 [3]，专注于开发先进的大语言模型（LLM）和相关技术 [40]。注册地址 [6]：浙江省杭州市拱墅区环城北路169号汇金国际大厦西1幢1201室 [6]。法定代表人为裴湉 [6]，
    经营范围包括技术服务、技术开发、软件开发等 [6]。
"""

# 创建模板对象
qa_template = RichPromptTemplate(qa_template_str)

# 准备变量
query = 'deepseek成立于哪一年？'

# 第一种 字符串方式替换
# prompt_text = qa_template.format(
#     query_str=query,
#     context_str=context_str
# )
# print(prompt_text)
# res = llm.complete(prompt_text)
# print(res)

# 第二种  消息列表
chat_prompt = qa_template.format_messages(
    query_str=query,
    context_str=context_str
)
print(chat_prompt)
res1 = llm.chat(chat_prompt)
print(res1)


