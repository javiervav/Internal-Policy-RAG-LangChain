import logging
from app.domain.repositories.document_repository import DocumentRepository
from app.domain.services.text_chunker import TextChunker
from app.domain.repositories.vector_store_repository import VectorStoreRepository

logger = logging.getLogger(__name__)


class LoadInitialDataUseCase:

    def __init__(
            self,
            document_repository: DocumentRepository,
            vector_store_repository: VectorStoreRepository,
            text_chunker: TextChunker,
    ):
        self._document_repository = document_repository
        self._text_chunker = text_chunker
        self._vector_store_repository = vector_store_repository

    async def execute(self):
        if not await self._vector_store_repository.is_empty():
            logger.info("Vector store already populated, skipping data load.")
            return

        document: str = await self._document_repository.load_document()

        chunks: list[str] = self._text_chunker.chunk(document)
        logger.info(f"Document split into {len(chunks)} chunks.")

        await self._vector_store_repository.add(chunks)
        logger.info(f"Stored {len(chunks)} chunks in vector store.")
