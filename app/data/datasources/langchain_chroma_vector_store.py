import asyncio
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from app.data.datasources.vector_store_datasource import VectorStoreDatasource

COLLECTION_NAME = "documents"


class LangChainChromaVectorStore(VectorStoreDatasource):

    def __init__(self, path: str = "./chroma_db"):
        self._store: Chroma = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=path,
            collection_metadata={"hnsw:space": "cosine"},
        )

    async def add(self, texts: list[str]) -> None:
        await self._store.aadd_texts(texts)

    async def is_empty(self) -> bool:
        result = await asyncio.to_thread(self._store.get)
        return len(result["ids"]) == 0

    def get_retriever(self, k: int, score_threshold: float) -> VectorStoreRetriever:
        return self._store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": score_threshold},
        )
