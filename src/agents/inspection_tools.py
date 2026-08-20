import json
import logging

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from rag.inspection_retriever import (
    search_inspection_training as retrieve_inspection_training,
)


logger = logging.getLogger(__name__)


class SearchInspectionTrainingInput(BaseModel):
    """检验培训知识库检索参数。"""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    query: str = Field(
        min_length=1,
        description=(
            "根据用户问题生成的中文检索语句，"
            "应包含缺陷名称、元件类型、AOI操作或检验流程等关键词。"
        ),
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=6,
        description="返回的相关知识块数量，通常使用默认值4。",
    )


@tool(
    "search_inspection_training",
    args_schema=SearchInspectionTrainingInput,
    description=(
        "检索《SMT检验员培训报告》。"
        "当用户询问AOI操作、检验流程、SMT物料、元件方向、"
        "缺件、偏移、少锡、连锡、浮高、反向等缺陷判定标准时使用。"
        "该工具只检索培训材料，不查询实时AOI检测结果。"
    ),
)
def search_inspection_training_tool(
    query: str,
    top_k: int = 4,
) -> str:
    """从SMT检验员培训知识库中检索相关证据和PPT页码。"""

    try:
        result = retrieve_inspection_training(
            query=query,
            top_k=top_k,
        )

        return json.dumps(
            {
                "ok": True,
                **result,
            },
            ensure_ascii=False,
        )

    except ValueError as exc:
        return json.dumps(
            {
                "ok": False,
                "error_type": "invalid_input",
                "message": str(exc),
            },
            ensure_ascii=False,
        )

    except Exception:
        logger.exception("检验培训知识库检索失败")

        return json.dumps(
            {
                "ok": False,
                "error_type": "retrieval_error",
                "message": "检验培训知识库暂时无法访问。",
            },
            ensure_ascii=False,
        )


INSPECTION_TOOLS: list[BaseTool] = [
    search_inspection_training_tool,
]