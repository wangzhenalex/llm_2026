import os
from dotenv import load_dotenv
from llama_cloud import LlamaCloud

load_dotenv()


# 初始化链接
client = LlamaCloud(api_key=os.getenv('LLAMA_CLOUD_API_KEY'))

# 第一步：上传文件
file = client.files.create(
    file="../data_file/财务管理文档.pdf",   # 本地文件路径
    purpose="parse",              # 固定写法，表示用于解析
)
print(f"文件上传成功，file_id: {file.id}")

# 第二步：解析文件
result = client.parsing.parse(
    file_id=file.id,
    tier="agentic",        # 解析层级（推荐 agentic，最高精度）
    version="latest",      # 使用最新版本的解析引擎
    expand=["markdown"],   # 返回 Markdown 格式
)
print(result)
with open('财务管理文档.md', 'a', encoding='utf-8')as f:
    # 第三步：获取解析结果
    for i, page in enumerate(result.markdown.pages):
        print(f"========== 第 {i+1} 页 ==========")
        print(repr(page.markdown))
        f.write(page.markdown)
        # print()

