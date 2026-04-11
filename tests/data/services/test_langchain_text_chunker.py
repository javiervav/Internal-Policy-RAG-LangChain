import pytest

from app.infrastructure.langchain_text_chunker import LangChainTextChunker


@pytest.fixture
def chunker():
    return LangChainTextChunker()


def test_chunk_text_should_return_correct_chunks(chunker):
    text = (
        "Title\n"
        "1. First section\n"
        "Content A\n"
        "2. Second section\n"
        "Content B"
    )

    result = chunker.chunk(text)

    assert result == [
        "Title",
        "1. First section\nContent A",
        "2. Second section\nContent B",
    ]
