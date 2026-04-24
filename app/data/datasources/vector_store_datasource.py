from abc import ABC, abstractmethod


class VectorStoreDatasource(ABC):

    @abstractmethod
    async def add(self, texts: list[str]) -> None:
        pass

    @abstractmethod
    async def is_empty(self) -> bool:
        pass
