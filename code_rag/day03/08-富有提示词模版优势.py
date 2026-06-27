from llama_index.core.prompts import RichPromptTemplate
import os
from dotenv import load_dotenv
from llama_index.llms.dashscope import DashScope

load_dotenv()

llm = DashScope(
    model_name='qwen-max',
    api_key=os.getenv('DASHSCOPE_API_KEY')
)


advanced_template = RichPromptTemplate(
    """
        {% chat role="system" %}
            你是一个智能助手。
        {% endchat %}

        {% chat role="user" %}
            {% if context_str %}
                上下文信息：
                {{ context_str }}
            {% endif %}

                问题：{{ query_str }}

            {% if need_code == "true" %}
                请同时给出完整的可运行代码示例。
            {% endif %}

            请用中文回答。
        {% endchat %}
"""
)

adv_prom = advanced_template.format(
    # context_str='这个是检索的数据',
    query_str='帮我介绍python列表',
    need_code='true'
)
print(adv_prom)

# print(llm.complete(adv_prom))