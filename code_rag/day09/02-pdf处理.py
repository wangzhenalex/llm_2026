import os
import re
from pathlib import Path

LOCAL_MODEL_DIR = r"/Users/zhenwang/Documents/LLM_2026/Local_model/PDF-Extract-Kit-1.0"
LOCAL_MINERU_CONFIG = os.path.join(os.path.dirname(__file__), "mineru.json")


os.environ["MINERU_MODEL_SOURCE"] = "local"
os.environ["MINERU_TOOLS_CONFIG_JSON"] = LOCAL_MINERU_CONFIG

from mineru.cli.common import do_parse
from mineru.data.data_reader_writer import FileBasedDataWriter

# ===== 输入 PDF =====
pdf_path = "../data_file/2020-03-17__厦门灿坤实业股份有限公司__200512__闽灿坤__2019年__年度报告.pdf"

with open(pdf_path, "rb") as f:
    pdf_bytes = f.read()

# ===== 输出目录 =====
output_dir = "output1"
os.makedirs(output_dir, exist_ok=True)

# ===== MinerU 要求：必须是「列表」 =====
pdf_file_names = [os.path.basename(pdf_path)]
pdf_bytes_list = [pdf_bytes]
p_lang_list = [""]   # 自动语言识别

# ===== 图片 writer =====
img_writer = FileBasedDataWriter(
    os.path.join(output_dir, "images")
)


def fix_markdown_headings(md_path):
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    new_lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped.startswith("#"):
            new_lines.append(line)
            continue

        title = stripped.lstrip("#").strip()

        if re.match(r"^第[一二三四五六七八九十]+节", title):
            new_lines.append(f"# {title}")
        elif re.match(r"^[一二三四五六七八九十]+、", title):
            new_lines.append(f"## {title}")
        elif re.match(r"^(\d+|[a-zA-Z])、", title):
            new_lines.append(f"### {title}")
        elif re.match(r"^（\d+）", title):
            new_lines.append(f"#### {title}")
        elif title.startswith(("√", "□", "单位：")):
            new_lines.append(title)
        else:
            new_lines.append(line)

    Path(md_path).write_text("\n".join(new_lines), encoding="utf-8")


def fix_output_markdown_headings(output_dir):
    for md_path in Path(output_dir).rglob("*.md"):
        fix_markdown_headings(md_path)


if __name__ == '__main__':

    # ===== 核心解析 =====
    do_parse(
        pdf_file_names=pdf_file_names,
        pdf_bytes_list=pdf_bytes_list,
        p_lang_list=p_lang_list,
        output_dir=output_dir,
        img_writer=img_writer,
        formula_enable=False,  # 关闭公式识别，规避transformers依赖链
        parse_method="auto"
    )

    fix_output_markdown_headings(output_dir)