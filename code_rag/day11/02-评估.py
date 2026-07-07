from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
# Import datasets before HuggingFaceEmbedding is loaded by base_llm to avoid a
# native-library import-order crash in this Windows conda environment.
from datasets import Dataset

from base_llm import llm, embed_model


documents = SimpleDirectoryReader(
    input_files=['../data_file/deepseek介绍.txt']  # 可选：限制文件类型
).load_data()

print(f"加载了 {len(documents)} 个文档")

# 构建向量索引（会自动 chunk + embedding）
index = VectorStoreIndex.from_documents(
    documents,
    embed_model=embed_model
)


# 创建 Query Engine，并使用自定义提示词
query_engine = index.as_query_engine(
    similarity_top_k=5,           # 检索前 5 个最相关片段
    streaming=True,               # 如果想流式输出可设为 True
    llm=llm
)

question = 'deepseek什么时候遭到攻击?'

response = query_engine.query(question)
print("\n回答：")
print(response)


# 问题
questions = [
  "DeepSeek 公司何时成立？由谁孕育创立？法定代表人是谁？",
  "DeepSeek 2024年12月26日发布了什么模型？生成速度有何提升？",
  "DeepSeek-R1 模型何时发布？后训练阶段用了什么关键技术？",
  "DeepSeek爆火后，英伟达和纳斯达克股价受何影响？",
  "DeepSeek在2025年1月底遭遇了什么安全事件？攻击来源哪里？",
  "截至2025年2月9日，DeepSeek App累计下载量和周活跃用户是多少？",
  "DeepSeek“开源周”何时进行？主要开源了什么？",
  "DeepSeek与哪些汽车企业有深度合作？举出至少3家。",
  "DeepSeek 2025年3月1日披露了什么推理系统信息？理论日利润多少？",
  "有哪些国家/地区限制DeepSeek？主要原因是什么？"
]
# 真实答案
ground_truths = [
  "DeepSeek成立于2023年7月17日，由幻方量化孕育创立，法定代表人为裴湉。",
  "发布了DeepSeek-V3模型。生成速度从V2.5的20 TPS提升至60 TPS（3倍提升）。",
  "2025年1月20日发布。在后训练阶段大规模使用强化学习（RL）技术。",
  "英伟达股价暴跌16.97%，市值蒸发近6000亿美元；纳斯达克大幅下跌。主要因市场担心AI芯片需求下降。",
  "遭受大规模恶意网络攻击。攻击IP主要来自美国，涉及僵尸网络。",
  "累计下载量超1.1亿次，周活跃用户最高近9700万。",
  "2025年2月下旬（2月21日启动，为期五天）。开源DeepGEMM、Flash MLA、DualPipe、DeepEP、3FS等。",
  "吉利汽车、比亚迪、岚图汽车、宝骏汽车、上汽荣威、江汽集团、极狐汽车、长安汽车、理想汽车等。",
  "发布《DeepSeek-V3/R1推理系统概览》，公布优化细节和成本信息。理论日利润346万元人民币（约47.5万美元）。",
  "澳大利亚、美国、意大利、韩国、台湾等。主要原因是数据隐私、国家安全、芯片来源担忧。"
]


# 模型回答
answers = []
# 检索的文档内容
contexts = []

# 把检索到的内容和回答的问题进行存储
for query in questions:
    answers.append(str(query_engine.query(query)))
    contexts.append([node.text for node in index.as_retriever().retrieve(query)])
print("question", questions)
print("answer", answers)
print("contexts", contexts)
print("ground_truth", ground_truths)
# 转换成字典
data_samples = {
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
}


# 字典转换为Dataset对象，便于高效处理数据并适配模型训练、评估等任务。
dataset = Dataset.from_dict(data_samples)

from ragas import evaluate
from ragas.integrations.llama_index import LlamaIndexEmbeddingsWrapper, LlamaIndexLLMWrapper
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,

)

ragas_llm = LlamaIndexLLMWrapper(llm)
ragas_embeddings = LlamaIndexEmbeddingsWrapper(embed_model)

# 进行评估
result = evaluate(
    dataset,
    metrics=[
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)
df = result.to_pandas()
print(df)
df.to_csv('ragas_reval.csv', index=True)


# 中转    服务器  账号


