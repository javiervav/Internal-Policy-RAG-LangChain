from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from app.domain.services.llm_service import LLMService

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a QA assistant that answers questions using only the provided context. "
        "You may draw direct conclusions from what the context states. "
        "If the context does not contain enough information to answer, respond exactly with: I don't know"
    )),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


class LangChainLLMService(LLMService):

    def __init__(self, model: str = "gpt-4o-mini"):
        self._model = ChatOpenAI(model=model)

    async def get_answer(self, question: str, context: str, max_output_tokens: int) -> str:
        prompt = PROMPT_TEMPLATE.format(question=question, context=context)
        response = await self._model.ainvoke(prompt)
        return str(response.content)
