from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag.inspection_loader import load_inspection_pptx


EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
COLLECTION_NAME = "inspection_training"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """创建并缓存本地Embedding模型。"""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


@lru_cache(maxsize=4)
def get_vector_store(project_root: str) -> Chroma:
    """连接持久化的Chroma向量库。"""

    root = Path(project_root).resolve()
    persist_directory = root / "data" / "vector" / COLLECTION_NAME

    persist_directory.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory),
    )


def get_index_documents(pptx_path: str | Path):
    """加载PPT并过滤不需要进入知识库的页面。"""
    #加载ppt
    documents = load_inspection_pptx(pptx_path)

    return [
        document
        for document in documents
        if 3 <= document.metadata["slide_number"] <= 32
    ]


def build_inspection_index(project_root: str | Path) -> int:
    """把检验员培训材料写入Chroma。"""

    root = Path(project_root).resolve()
    pptx_path = root / "检验员培训报告.pptx"

    documents = get_index_documents(pptx_path)

    document_ids = [
        f"inspection-training-slide-{document.metadata['slide_number']}"
        for document in documents
    ]

    vector_store = get_vector_store(str(root))

    vector_store.add_documents(
        documents=documents,
        ids=document_ids,
    )

    return len(documents)