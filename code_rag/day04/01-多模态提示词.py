from llama_index.core.prompts import RichPromptTemplate

# 图片数据怎么传递       base64
from llama_index.core.base.llms.types import ImageBlock



multi_modal_template_str = """
{% chat role="system" %}
    你是一个专业的图像理解专家。请仔细观察图片内容，并回答用户的问题。
{% endchat %}

{% chat role="user" %}
    {% for image_path in image_list %}
        图片 {{ loop.index }}：
        {{ image_path | image }}
    {% endfor %}


    用户问题：{{ query_str }}
    请用中文回答，并分别描述每张图片的关键内容，最后总结它们的共同点。

{% endchat %}

"""
multi_modal_template = RichPromptTemplate(multi_modal_template_str)


# ==================== 生成消息并调用 ====================
messages = multi_modal_template.format_messages(
    image_list=[
        "../data_file/img.png",
        "../data_file/img_1.png"
    ],

    query_str="这些图片里有什么共同点？"

)
# print(messages)

import os
from dotenv import load_dotenv
load_dotenv()
from llama_index.llms.dashscope import DashScope  # 后续跟新
from llama_index.llms.openai_like import OpenAILike


# llamaindex对国内的模型兼容不是很好      封装单独sdk  DashScope  ImageBlock
# llm = DashScope(
#     model_name='qwen3.5-omni-flash',
#     api_key=os.getenv('DASHSCOPE_API_KEY')
# )

llm = OpenAILike(
    model="qwen3.5-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    api_base=os.getenv("DASHSCOPE_BASE_URL"),
    is_chat_model=True,   # 是否是 Chat Model
)


res = llm.chat(messages)
print(res)



