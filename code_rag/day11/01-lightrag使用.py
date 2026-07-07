import asyncio
import os


from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from dotenv import load_dotenv
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status
from sentence_transformers import SentenceTransformer
from lightrag import prompt



load_dotenv()

# 创建嵌入模型
model_name = r'/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-m3'
WORKING_DIR = 'light_test'
model = SentenceTransformer(model_name)


async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    return await openai_complete_if_cache(
        model="qwen-plus-latest",
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        **kwargs
    )


async def local_embedding_func(texts):
    embeddings = model.encode(texts, convert_to_numpy=True, batch_size=2)  # 生成嵌入
    return embeddings


async def initialize_rag():
    rag = LightRAG(
        llm_model_func=llm_func,
        # 使用自定义本地嵌入函数
        embedding_func=EmbeddingFunc(
            embedding_dim=1024,  # 模型维度，根据你的模型调整
            max_token_size=8192,  # 最大 token 长度，根据模型调整
            func=local_embedding_func  # 传入你的函数（异步或同步）
        ),
        vector_storage="FaissVectorDBStorage",
        # window 添加之后会报错 RuntimeError: Event loop is closed   使用get_event_loop启动协程
        graph_storage='Neo4JStorage',

    )
    # IMPORTANT: Both initialization calls are required!
    await rag.initialize_storages()  # Initialize storage backends
    await initialize_pipeline_status()  # Initialize processing pipeline

    return rag


async def main():
    rag = await initialize_rag()
    # 清全部缓存
    # await rag.aclear_cache()
    with open('../data_file/西游记.txt', 'r', encoding='utf-8') as f:
        data = f.read()
    # task = loop.create_task(rag.ainsert(data))
    # await asyncio.gather(task)
    # await rag.ainsert(data)
    da1 = await rag.aquery("谁告诉孙悟空有金箍棒的", param=QueryParam(mode="naive"))  # 传统向量检索
    print('向量检索结果：', da1)
    print("---------------------------------------------------------------------------------------------------------")
    da2 = await rag.aquery("谁告诉孙悟空有金箍棒的", param=QueryParam(mode="local"))  # 底层精确
    print('底层精确结果：', da2)
    print("---------------------------------------------------------------------------------------------------------")
    da3 = await rag.aquery("谁告诉孙悟空有金箍棒的", param=QueryParam(mode="global"))  # 高层全局
    print('高层全局结果：', da3)
    print("---------------------------------------------------------------------------------------------------------")
    da4 = await rag.aquery("谁告诉孙悟空有金箍棒的", param=QueryParam(mode="hybrid"))  # 推荐融合
    print('混合检索结果：', da4)

    # 提供给大模型   用户问题    向量检索到的内容   图关系   源文档      拼接提示词
    await rag.ainsert(data)

if __name__ == "__main__":
    # asyncio.run(main())
    loop = asyncio.get_event_loop()
    loop.run_until_complete(main())
