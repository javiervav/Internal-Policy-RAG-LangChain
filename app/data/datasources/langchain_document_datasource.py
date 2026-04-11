from pathlib import Path
import asyncio
from langchain_community.document_loaders import PyPDFLoader
from app.data.datasources.document_datasource import DocumentDatasource

DOCUMENT_PATH = Path(__file__).parents[3] / "documents" / "Internal Policy.pdf"


class LangChainDocumentDatasource(DocumentDatasource):
    def __init__(self, path: Path = DOCUMENT_PATH):
        self.path = path

    async def load(self) -> str:
        return await asyncio.to_thread(self._load_pdf)

    def _load_pdf(self) -> str:
        loader = PyPDFLoader(self.path)
        documents = loader.load()
        return "\n".join(doc.page_content for doc in documents)