from langchain_openai import OpenAIEmbeddings
from app.domain.services.embedding_service import EmbeddingService


class LangChainEmbeddingService(EmbeddingService):

    def __init__(self, model: str = "text-embedding-3-small"):
        self._embeddings = OpenAIEmbeddings(model=model)

    async def embed_text(self, text: str) -> list[float]:
        return await self._embeddings.aembed_query(text)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return await self._embeddings.aembed_documents(texts)