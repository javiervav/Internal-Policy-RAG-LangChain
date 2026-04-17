from openai._client import AsyncOpenAI

from app.data.datasources.langchain_chroma_vector_store import LangChainChromaVectorStore
from app.data.datasources.langchain_document_datasource import LangChainDocumentDatasource
from app.data.repositories.vector_store_repository_impl import VectorStoreRepositoryImpl
from app.data.repositories.document_repository_impl import DocumentRepositoryImpl
from app.infrastructure.langchain_text_chunker import LangChainTextChunker
from app.domain.usecases.ask_question_use_case import AskQuestionUseCase
from app.domain.usecases.load_initial_data_use_case import LoadInitialDataUseCase
from app.infrastructure.langchain_llm_service import LangChainLLMService
from app.infrastructure.openai_llm_service import OpenAILLMService


class Container:

    def __init__(self):
        document_datasource = LangChainDocumentDatasource()
        document_repository = DocumentRepositoryImpl(document_datasource)

        text_chunker = LangChainTextChunker()

        llm_service = LangChainLLMService()

        vector_store_datasource = LangChainChromaVectorStore()
        vector_store_repository = VectorStoreRepositoryImpl(vector_store_datasource)

        self.load_initial_data_use_case = LoadInitialDataUseCase(
            document_repository=document_repository,
            vector_store_repository=vector_store_repository,
            text_chunker=text_chunker,
        )

        self.ask_question_use_case = AskQuestionUseCase(
            vector_store_repository=vector_store_repository,
            llm_service=llm_service,
        )