from pathlib import Path
import unicodedata
from langchain_core.documents import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


DEFECT_BY_SLIDE = {
    21: "偏移",
    22: "偏移",
    23: "缺件",
    24: "多件",
    25: "立碑",
    26: "反背",
    27: "连锡",
    28: "反向",
    29: "少锡",
    30: "浮高/翘脚",
    31: "开焊/虚焊",
    32: "人工目检",
}


def get_section(slide_number: int) -> str:
    """根据PPT页码判断所属章节。"""

    if 3 <= slide_number <= 6:
        return "后检段工作流程"

    if 7 <= slide_number <= 12:
        return "SMT基本物料认知"

    if 13 <= slide_number <= 19:
        return "AOI工作原理及使用"

    if 20 <= slide_number <= 32:
        return "元器件不良判定与标准"

    return "其他"


def normalize_text(text: str) -> str:
    """统一Unicode字符、清理多余空格和空行。"""

    text = unicodedata.normalize("NFKC", text)

    lines = []

    for line in text.splitlines():
        cleaned_line = " ".join(line.split())

        if cleaned_line:
            lines.append(cleaned_line)

    return "\n".join(lines)


def extract_shape_text(shape) -> str:
    """从普通文本框、表格和组合图形中提取文字。"""

    parts: list[str] = []

    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child_shape in shape.shapes:
            child_text = extract_shape_text(child_shape)

            if child_text:
                parts.append(child_text)

    if getattr(shape, "has_text_frame", False):
        text = normalize_text(shape.text)

        if text:
            parts.append(text)

    if getattr(shape, "has_table", False):
        for row in shape.table.rows:
            cells = [
                normalize_text(cell.text)
                for cell in row.cells
                if normalize_text(cell.text)
            ]

            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def extract_slide_text(slide) -> str:
    """按照图形从上到下、从左到右的顺序提取整页文字。"""

    text_blocks: list[tuple[int, int, str]] = []

    for shape in slide.shapes:
        text = extract_shape_text(shape)

        if text:
            text_blocks.append((shape.top, shape.left, text))

    text_blocks.sort(key=lambda item: (item[0], item[1]))

    return "\n".join(text for _, _, text in text_blocks)


def load_inspection_pptx(pptx_path: str | Path) -> list[Document]:
    """把检验员培训PPT转换为LangChain Document列表。"""

    path = Path(pptx_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"找不到PPT文件：{path}")

    presentation = Presentation(path)
    documents: list[Document] = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        raw_text = extract_slide_text(slide)
        section = get_section(slide_number)
        defect_type = DEFECT_BY_SLIDE.get(slide_number, "")

        searchable_content = "\n".join(
            part
            for part in [
                "文档：SMT检验员培训报告",
                f"章节：{section}",
                f"页码：第{slide_number}页",
                f"缺陷类型：{defect_type}" if defect_type else "",
                "",
                raw_text,
            ]
            if part
        )

        document = Document(
            page_content=searchable_content,
            metadata={
                "source": path.name,
                "source_path": str(path),
                "document_title": "SMT检验员培训报告",
                "slide_number": slide_number,
                "section": section,
                "defect_type": defect_type,
            },
        )

        documents.append(document)

    return documents