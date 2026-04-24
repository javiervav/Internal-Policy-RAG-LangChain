import logging
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.vectorstores.base import VectorStoreRetriever
from langchain_openai import ChatOpenAI
from app.data.datasources.langchain_chroma_vector_store import LangChainChromaVectorStore
from app.domain.services.rag_service import RAGService

logger = logging.getLogger(__name__)

MAX_RESULTS = 3
SIMILARITY_THRESHOLD = 0.3

PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a QA assistant that answers questions using only the provided context. "
        "You may draw direct conclusions from what the context states. "
        "If the context does not contain enough information to answer, respond exactly with: I don't know"
    )),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


class LangChainAskQuestionChain(RAGService):

    def __init__(self, vector_store: LangChainChromaVectorStore):
        retriever: VectorStoreRetriever = vector_store.get_retriever(
            k=MAX_RESULTS,
            score_threshold=SIMILARITY_THRESHOLD
        )

        # LCEL pipeline — each | passes the output of one step as input to the next.
        # The input to the whole chain is the question string passed to ainvoke() in execute().
        #
        # Step 1 — the dict is a RunnableParallel: it runs both values on the same input (the question) and produces a dict for the prompt:
        #   - "context": the question goes through the retriever (fetches Documents) and then _format_docs (joins their text into a single string)
        #   - "question": RunnablePassthrough lets the original question flow through unchanged, so it is still available to the prompt alongside the context
        # Step 2 — PROMPT: fills {context} and {question} into the template → list of messages
        # Step 3 — ChatOpenAI: sends the messages to the model → AIMessage
        # Step 4 — StrOutputParser: extracts the text content from AIMessage → plain str
        self._chain = (
                {"context": retriever | self._format_docs, "question": RunnablePassthrough()}
                | PROMPT
                | ChatOpenAI(model="gpt-4o-mini")
                | StrOutputParser()
        )

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    async def execute(self, question: str) -> str:
        logger.info(f"Asking question: {question}")
        answer = await self._chain.ainvoke(question)
        logger.info(f"Answer: {answer}")
        return answer
