from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.storage.chat_store.redis import RedisChatStore
from base_llm import llm, embed_model


# 创建RedisChatStore
chat_store = RedisChatStore(
    redis_url="redis://localhost:6379"
)

# 创建Memory
memory = ChatMemoryBuffer(
    token_limit=1500,
    chat_store=chat_store,
    chat_store_key="user1"
)


# 加载文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()

# 创建索引
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

# 创建ChatEngine
chat_engine = index.as_chat_engine(
    chat_mode="best",
    memory=memory,
    verbose=True,
    llm=llm
)

# 开始聊天
response = chat_engine.chat("萧炎的斗之力多少段")
print(response)

print('-'*100)
response = chat_engine.chat("萧薰儿比他高多少")
print(response)
