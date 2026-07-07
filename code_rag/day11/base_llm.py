import os

import pyarrow  # noqa: F401
import torch
from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.dashscope import DashScope

device = "mps" if torch.backends.mps.is_available() else "cpu"

load_dotenv()

llm = DashScope(
    model_name="qwen-max",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
)

embed_model = HuggingFaceEmbedding(
    model_name=r"/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-m3",
    device=device
)
