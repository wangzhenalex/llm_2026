from llama_index.core import StorageContext, load_index_from_storage, get_response_synthesizer
from base_llm import llm, embed_model
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers.type import ResponseMode

new_storage_context = StorageContext.from_defaults(persist_dir="test")
# 通过索引文件  对存储的文档进行加载
index = load_index_from_storage(new_storage_context, embed_model=embed_model)
# 创建检索器
retriever = index.as_retriever(
    similarity_top_k=2,
)

# 配置响应合成器
response_synthesizer = get_response_synthesizer(
    response_mode=ResponseMode.TREE_SUMMARIZE,
    # streaming=True,
    llm=llm
)


query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer
)
res = query_engine.query("萧薰儿的斗之力是多少？比他高多少？")
# 默认返回的数据
# print(res.text)
print(repr(res))


