from llama_index.core import SimpleDirectoryReader


def parser():
    pass

reader = SimpleDirectoryReader(
    input_files=["../data_file/deepseek介绍.txt"],                    # 文件夹路径
)

print(reader.load_data()[0].model_dump_json(indent=2))