from app.data.datasources.langchain_chroma_vector_store import LangChainChromaVectorStore
from app.data.datasources.langchain_document_datasource import LangChainDocumentDatasource
from app.data.repositories.vector_store_repository_impl import VectorStoreRepositoryImpl
from app.data.repositories.document_repository_impl import DocumentRepositoryImpl
from app.infrastructure.langchain_text_chunker import LangChainTextChunker
from app.infrastructure.langchain_ask_chain import LangChainAskQuestionChain
from app.domain.usecases.ask_question_use_case import AskQuestionUseCase
from app.domain.usecases.load_initial_data_use_case import LoadInitialDataUseCase


class Container:

    def __init__(self):
        document_datasource = LangChainDocumentDatasource()
        document_repository = DocumentRepositoryImpl(document_datasource)

        text_chunker = LangChainTextChunker()

        vector_store_datasource = LangChainChromaVectorStore()
        vector_store_repository = VectorStoreRepositoryImpl(vector_store_datasource)

        self.load_initial_data_use_case = LoadInitialDataUseCase(
            document_repository=document_repository,
            vector_store_repository=vector_store_repository,
            text_chunker=text_chunker,
        )

        rag_service = LangChainAskQuestionChain(
            vector_store=vector_store_datasource,
        )

        self.ask_question_use_case: AskQuestionUseCase = AskQuestionUseCase(
            rag_service=rag_service,
        )