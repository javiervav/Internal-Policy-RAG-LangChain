from abc import ABC, abstractmethod


class RAGService(ABC):

    @abstractmethod
    async def execute(self, question: str) -> str:
        pass