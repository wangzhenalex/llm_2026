
from llama_index.core.prompts import RichPromptTemplate

'''
{% for example in examples %}

{% endfor %}

'''

few_shot_template_str = """
    {% chat role="system" %}
        你是一个严谨的技术助手。请参考以下示例的回答风格和结构。
    {% endchat %}
    
    {% for example in examples %}
        {% chat role="user" %}
            问题：{{ example.question }}
        {% endchat %}
        {% chat role="assistant" %}
            {{ example.answer }}
        {% endchat %}
    {% endfor %}
    
    {% chat role="user" %}
        问题：{{ query_str }}
    {% endchat %}
"""

# 调用时传入示例列表
examples = [
    {"question": "Qwen-Plus 适合什么场景？", "answer": "Qwen-Plus 适合日常任务、长上下文处理，性价比高。"},
    {"question": "什么是 RAG？", "answer": "RAG（Retrieval-Augmented Generation）是检索增强生成技术，能让大模型使用外部知识回答问题。"}
]


few_shot_template = RichPromptTemplate(few_shot_template_str)

res = few_shot_template.format(
    examples=examples,
    query_str='千问的优势是什么'
)
print(res)






