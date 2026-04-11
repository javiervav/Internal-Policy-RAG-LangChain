import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.domain.services.text_chunker import TextChunker


class LangChainTextChunker(TextChunker):

    # Splits on the newline before a section header like "1. " or "12. ".
    _SECTION_PATTERN = re.compile(r'\n(?=\d+\.\s)')

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self._chunk_size = chunk_size
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, text: str) -> list[str]:
        sections = self._SECTION_PATTERN.split(text)
        sections = [s.strip() for s in sections if s.strip()]

        chunks = []
        for section in sections:
            if len(section) <= self._chunk_size:
                chunks.append(section)
            else:
                chunks.extend(self._splitter.split_text(section))

        return chunks
