from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter



split = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50,
    paragraph_separator='\n\n'
)

# 读取文件
documents = SimpleDirectoryReader(input_files=['../data_file/小说.txt']).load_data()


nodes = split.get_nodes_from_documents(documents)
for node in nodes:
    print(node.model_dump_json(indent=2))
    print("*" * 100)

    # “放心吧，父亲，我会尽力的！       ”抚摸着手指上的古朴戒指，萧炎抬头喃喃道.

# 句子分割器     先按照句子分割
'''
100个字符    

30个字符   

40个字符    

600字符     512        100

30字符长度  


拼接

分割文档    \n\n\n   
符号分割    "[^,.;。？！]+[,.;。？！]?|[,.;。？！]"
合并   判断你的长度是否大于  自己设定的chunk_size     
添加  元数据   以及关系   



数据清洗    写成代码      大模型处理   专门的处理工具       
手动处理    


'''




# “萧媚，斗之气：七段！级别:高级！”
# “耶！
# ”听着测验员所喊出的成绩，少女脸颊扬起了得意的笑容…
# “啧啧，七段斗之气，真了不起，按这进度，恐怕顶多只需要三年时间，她就能称为一名真正的斗者了吧…”
# “不愧是家族中种子级别的人物啊…”
# 听着人群中传来的一阵阵羡慕声，少女脸颊上的笑容更是多了几分，虚荣心，这是很多女孩都无法抗拒的诱惑…
# 与平日里的几个姐妹互相笑谈着，萧媚的视线，忽然的透过周围的人群，停在了人群外的那一道孤单身影上…
# 皱眉思虑了瞬间，萧媚还是打消了过去的念头，现在的两人，已经不在同一个阶层之上，以萧炎最近几年的表现，成年后，顶多只能作为家族中的下层人员，而天赋优秀的她，则将会成为家族重点培养的强者，前途可以说是不可限量."



