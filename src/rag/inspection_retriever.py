from pathlib import Path
from typing import Any

from rag.inspection_vector_store import get_vector_store


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_metadata_filter(
    section: str | None,
    defect_type: str | None,
) -> dict[str, Any] | None:
    """根据章节和缺陷类型构造Chroma过滤条件。"""

    conditions = []

    if section:
        conditions.append({"section": section})

    if defect_type:
        conditions.append({"defect_type": defect_type})

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


def search_inspection_training(
    query: str,
    *,
    top_k: int = 4,
    section: str | None = None,
    defect_type: str | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """检索SMT检验员培训知识库，返回结构化证据。"""

    query = query.strip()

    if not query:
        raise ValueError("query不能为空")

    if not 1 <= top_k <= 10:
        raise ValueError("top_k必须在1到10之间")

    root = Path(project_root or PROJECT_ROOT).resolve()
    vector_store = get_vector_store(str(root))

    metadata_filter = build_metadata_filter(
        section=section,
        defect_type=defect_type,
    )

    search_kwargs: dict[str, Any] = {
        "query": query,
        "k": top_k,
    }

    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    raw_results = vector_store.similarity_search_with_score(
        **search_kwargs
    )

    results = []

    for rank, (document, distance) in enumerate(
        raw_results,
        start=1,
    ):
        metadata = document.metadata
        slide_number = metadata.get("slide_number")

        results.append(
            {
                "rank": rank,
                "content": document.page_content,
                "source": metadata.get(
                    "source",
                    "检验员培训报告.pptx",
                ),
                "document_title": metadata.get(
                    "document_title",
                    "SMT检验员培训报告",
                ),
                "slide_number": slide_number,
                "section": metadata.get("section", ""),
                "defect_type": metadata.get(
                    "defect_type",
                    "",
                ),
                "distance": round(float(distance), 6),
                "citation": (
                    f"[检验员培训报告，第{slide_number}页]"
                ),
            }
        )

    return {
        "query": query,
        "found": bool(results),
        "count": len(results),
        "results": results,
    }