import os
from llama_index.core import PromptTemplate, Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.llms.dashscope import DashScope
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from dotenv import load_dotenv

load_dotenv()

Settings.llm = DashScope(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    api_base=os.getenv("DASHSCOPE_API_BASE")
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name=os.path.expanduser(r"~/Documents/LLM_2026/Local_model/bge-base-zh-v1.5"),
)
# 读取文档
documents = SimpleDirectoryReader(
    input_files=[os.path.expanduser('~/Documents/LLM_2026/data_file/deepseek介绍.txt')]  # 可选：限制文件类型
).load_data()

# 创建索引
index = VectorStoreIndex.from_documents(
    documents,
    show_progress=True
)
# 创建检索器   问题查询引擎
query_engine = index.as_query_engine(
    similarity_top_k=5,           # 检索前 5 个最相关片段
)

res = query_engine.query('deepseek什么时候遭受的攻击?')
print(res)

