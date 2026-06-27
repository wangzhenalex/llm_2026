from llama_index.core.prompts import RichPromptTemplate, ChatPromptTemplate
from llama_index.core import ChatPromptTemplate


# Langchain   agent        Langchain4j

def get_Data(**kwargs):
    # 用来根据用户问题检索向量数据库
    print('传递的数据:', kwargs)
    return [
        {"question": "Qwen-Plus 和 Qwen-Max 哪个更快？",
         "answer": "Qwen-Plus 通常响应更快，Qwen-Max 能力更强但速度稍慢。"},
        {"question": "如何调用 Ollama？", "answer": "使用 Ollama(model='qwen2.5:7b') 初始化模型。"}
    ]


dynamic_template = RichPromptTemplate(
    """
    {% chat role="system" %}
        你是一个专业助手，请参考下面的示例回答。
    {% endchat %}

    {% chat role="user" %}
        {% for ex in examples %}
            问题：{{ ex.question }}
            答案：{{ ex.answer }}
        {% endfor %}
        现在回答：{{ query_str }}
    {% endchat %}
""",
    # 动态注入
    function_mappings={'examples': get_Data}
)
messages = dynamic_template.format(query_str="Qwen-Plus 和 Qwen-Max 的价格区别？")
print(messages)