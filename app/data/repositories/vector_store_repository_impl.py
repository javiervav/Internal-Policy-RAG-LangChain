from app.data.datasources.vector_store_datasource import VectorStoreDatasource
from app.domain.repositories.vector_store_repository import VectorStoreRepository


class VectorStoreRepositoryImpl(VectorStoreRepository):

    def __init__(self, vector_store_datasource: VectorStoreDatasource):
        self._vector_store_datasource = vector_store_datasource

    async def add(self, texts: list[str]) -> None:
        await self._vector_store_datasource.add(texts)

    async def get_relevant_documents(self, question: str, max_results: int, threshold: float) -> list[str]:
        return await self._vector_store_datasource.search_similarities(question, max_results, threshold)

    async def is_empty(self) -> bool:
        return await self._vector_store_datasource.is_empty()
