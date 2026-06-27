import os
import torch

from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.dashscope import DashScope
from llama_index.llms.ollama import Ollama

device = "mps" if torch.backends.mps.is_available() else "cpu"


load_dotenv()

# 使用阿里百炼平台
# llm = DashScope(
#     model_name="qwen-max",
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
# )

# 使用本地ollama
llm = Ollama(
    model="qwen:7b-q4_K_M",
    timeout=3*1000.0,
    keep_alive="120m"  # 模型常驻内存120分钟
)

embed_model = HuggingFaceEmbedding(
    model_name=r"/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-m3",
    device=device,
)
