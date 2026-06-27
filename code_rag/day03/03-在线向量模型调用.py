
from llama_index.embeddings.dashscope import DashScopeEmbedding
import os
from dotenv import load_dotenv
load_dotenv()

emb = DashScopeEmbedding(
    model_name='text-embedding-v3',
    api_key=os.getenv("DASHSCOPE_API_KEY")
)

# 问题转向量
res = emb.get_query_embedding('你好')
print(res)

# 文档转向量  有向量模型   问题加载 和文档加载方式不一样
res1 = emb.get_text_embedding('你好')
print(res == res1)


aa = emb.get_text_embedding_batch(['你', '你好'])
print(aa)



