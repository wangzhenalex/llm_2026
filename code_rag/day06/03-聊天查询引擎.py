from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from base_llm import llm, embed_model

# # 加载文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 创建索引对象
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

chat_engine = index.as_chat_engine(llm=llm, chat_mode='context')

print(chat_engine.chat("萧炎斗之力是多少段？"))
# 不知道代指谁   他
print(chat_engine.chat("萧薰儿的斗之力是多少？比他高多少？"))


# 模式v
# context   问题检索 +  获取节点   + 读取记忆  所有的对话  检索的内容 问题
# CONDENSE_QUESTION  问题   读取记忆  对记忆和问题进行精炼    改写问题    检索   提示词    修改之后的问题  以及  检索的文档   历史对话记录  不会传给 大模型
# CONDENSE_PLUS_CONTEXT   读取记忆   对记忆进行精炼    生成问题   检索