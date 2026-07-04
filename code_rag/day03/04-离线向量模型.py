# from modelscope import snapshot_download
# # BAAI/bge-m3 模型名字   cache_dir：下载位置
# model_dir = snapshot_download('BAAI/bge-m3', cache_dir=r"D:\LLM\Local_model")
import time

# pip install llama-index-embeddings-huggingface
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


# 下载pytorch   121   cu118
emb = HuggingFaceEmbedding(
    model_name=r'/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-m3',
    # 独立显卡 把 cpu  换成gpu 跑
    device='cuda'
)


aa = time.time()
# 一定会比 cpu快
res = emb.get_query_embedding('你好')
res1 = emb.get_text_embedding('你好')
print(res)

print(time.time() - aa)

# 显卡驱动   cuda  大于 11.8      没有大于这个版本  更新驱动
# 没有独立显卡跑不了
# mac直接下载 torch



