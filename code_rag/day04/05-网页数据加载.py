from llama_index.readers.web import FireCrawlWebReader
import os
from dotenv import load_dotenv

load_dotenv()

reader = FireCrawlWebReader(
    api_key=os.getenv("FIRECRAWL_API_KEY"),   # 需要去 https://firecrawl.dev 免费注册获取
    mode="scrape",          # "scrape" 单页 | "crawl" 整站爬取
)

# 加载单个或多个 URL
documents = reader.load_data("https://careers.tencent.com/jobdesc.html?postId=2001186280909725696")
print(documents[0].text)