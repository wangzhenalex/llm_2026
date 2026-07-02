from llama_index.core.node_parser import MarkdownElementNodeParser
from llama_index.core import SimpleDirectoryReader
from llama_index.core import Settings
from base_llm import llm, embed_model

# LlamaIndex默认使用的大模型被替换为百炼
Settings.llm = llm
# 加载本地的嵌入模型
Settings.embed_model = embed_model

# 自定义你的提示词
# 建议：明确告诉 AI 保持简洁，并提取关键的关键词（如命令、字段名）
MY_CUSTOM_SUMMARY_QUERY = (
    "你是一个技术文档解析助手。请提取以下 Markdown 表格或内容的极简摘要。"
    "要求：1. 严禁啰嗦；2. 必须包含表格中的关键实体词（如 API 路径、参数名、状态码）；"
    "3. 如果是代码相关内容，请保留具体的命令名称。请用中文摘要"
)


# 读取文件+解析文档
md_docs = documents = SimpleDirectoryReader(
        input_files=["../data_file/test.md"]
    ).load_data()
# 是否建立前后节点
parser1 = MarkdownElementNodeParser(include_prev_next_rel=True, summary_query_str=MY_CUSTOM_SUMMARY_QUERY)
nodes = parser1.get_nodes_from_documents(md_docs)
# print(nodes)

for node in nodes:
    print()
    print(node.model_dump_json(indent=2))
