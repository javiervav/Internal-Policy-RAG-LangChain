from app.domain.services.rag_service import RAGService


class AskQuestionUseCase:

    def __init__(self, rag_service: RAGService):
        self._rag_service = rag_service

    async def execute(self, question: str) -> str:
        return await self._rag_service.execute(question)