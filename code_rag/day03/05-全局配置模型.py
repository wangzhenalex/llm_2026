from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# llama_index  没有做显示传递模型的 都会调用Settings中的模型

# 全局配置 LLM（以后所有组件都会自动使用这个模型）
Settings.llm = Ollama(
    model='qwen2.5:7b',
    request_timeout=120,      # 强烈建议调大，本地模型容易超时
)

Settings.embed_model = HuggingFaceEmbedding(
    model_name=r"/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-m3",
)


response = Settings.llm.complete("你好")
print(response.text)

embedding = Settings.embed_model.get_query_embedding('你好')
print(embedding)