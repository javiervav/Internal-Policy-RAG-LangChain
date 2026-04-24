# Internal Policy RAG

This project uses a Retrieval-Augmented Generation (RAG) approach to query and extract information from TechSolutions S.L.'s internal policy document. It is built with **LangChain** and follows **Clean Architecture** principles.

## Features

- Retrieval-Augmented Generation (RAG) over internal documents
- Clean Architecture with clear separation of concerns
- LangChain LCEL pipeline for retrieval and generation
- Persistent vector store with Chroma
- REST API with FastAPI
- Automated evaluation pipeline (LLM-as-judge)
- Simple UI for interaction

## Screenshot

![UI Screenshot](https://github.com/user-attachments/assets/35197c68-a24a-483a-b27a-9a3c4fab9bee)

## RAG Pipeline

There are two flows: **indexing** (run once on startup) and **querying** (every `/ask` request).

```mermaid
flowchart TD
    subgraph Indexing ["Indexing — on startup"]
        A[PDF file] --> B[PyPDFLoader]
        B --> C[Raw text]
        C --> D[LangChainTextChunker split by section + RecursiveCharacterTextSplitter]
        D --> E[Text chunks]
        E --> F[OpenAIEmbeddings text-embedding-3-small]
        F --> G[(Chroma persistent store)]
    end

    subgraph Querying ["Querying — POST /ask"]
        H[User question] --> I[Chroma retriever similarity score threshold]
        G --> I
        I --> J[Top-k relevant chunks]
        J --> K[ChatPromptTemplate system prompt + context + question]
        H --> K
        K --> L[gpt-4o-mini]
        L --> M[Answer]
    end
```

## Architecture

The project follows **Clean Architecture**. Dependencies only point inward: infrastructure and data layers depend on the domain, never the other way around.

```
app/
├── api/             # Entry point (FastAPI)
├── domain/          # Core business logic — no framework dependencies
│   ├── repositories/
│   ├── services/
│   └── usecases/
├── data/            # Repository & datasource implementations
│   ├── datasources/
│   └── repositories/
├── infrastructure/  # External service implementations (LangChain)
└── di/              # Dependency injection container
```

### Domain layer (`app/domain/`)

The heart of the application. Contains no external dependencies — only pure Python and abstract interfaces.

- **Repository interfaces** — Abstract contracts for data access (`DocumentRepository`, `VectorStoreRepository`). The domain defines *what* it needs, not *how* it is implemented.
- **Service interfaces** — Abstract contracts for external capabilities (`RAGService`, `TextChunker`).
- **Use cases** — Orchestrate the business logic:
  - `LoadInitialDataUseCase` — Reads source documents, splits them into chunks, and stores them in the vector store.
  - `AskQuestionUseCase` — Delegates to `RAGService` to retrieve relevant chunks and produce a grounded answer.

### Data layer (`app/data/`)

Implements the repository interfaces defined in the domain.

- **Datasources** — Low-level I/O abstractions:
  - `LangChainDocumentDatasource` — Reads PDF documents from the local filesystem using LangChain's `PyPDFLoader`.
  - `LangChainChromaVectorStore` — Persists text chunks to disk using [Chroma](https://www.trychroma.com/) and OpenAI embeddings (`text-embedding-3-small`), with cosine similarity. The store survives server restarts, so documents are only indexed once.
- **Repositories** — Implement the domain repository interfaces by composing datasources (`DocumentRepositoryImpl`, `VectorStoreRepositoryImpl`).

### Infrastructure layer (`app/infrastructure/`)

Implements the service interfaces defined in the domain using LangChain.

- `LangChainAskQuestionChain` — Implements `RAGService`. Builds an **LCEL pipeline** that retrieves relevant document chunks from Chroma and sends them as context to `gpt-4o-mini` to produce a grounded answer.
- `LangChainTextChunker` — Implements `TextChunker`. Splits documents by section headers first, then uses `RecursiveCharacterTextSplitter` for sections that exceed the chunk size.

### API layer (`app/api/`)

The outermost layer. Exposes the application over HTTP using **FastAPI**.

- On startup, triggers `LoadInitialDataUseCase` to index the documents.
- `POST /ask?question=...` — Delegates to `AskQuestionUseCase` and returns the answer.

### Dependency injection (`app/di/`)

The `Container` class wires together all concrete implementations and injects them into use cases. This is the only place in the codebase where concrete classes are instantiated and assembled, keeping every other layer decoupled.

## Tech stack

| Concern | Library |
| --- | --- |
| REST API | FastAPI + Uvicorn |
| LLM | LangChain + OpenAI (`gpt-4o-mini`) |
| Embeddings | LangChain + OpenAI (`text-embedding-3-small`) |
| PDF parsing | LangChain `PyPDFLoader` |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` |
| Vector store | LangChain + Chroma (persistent, cosine similarity) |
| Testing | pytest + pytest-asyncio |

## Setup

1. Clone the repository and navigate into it


2. Create and activate a virtual environment:
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_key_here
   ```

5. Run the server:
   ```bash
   fastapi dev app/api/main.py
   ```

6. Open `http://localhost:8000` in your browser and ask a question. Some examples:
   - Can I use software for personal purposes?
   - How many vacation days do I have?

## Running tests

```bash
pytest
```

## Evaluation

The `eval/` folder contains a script that measures the quality of the RAG pipeline using an **LLM-as-judge** approach.

For each test case in `eval/test_cases.json`, the script:
1. Runs the question through the pipeline
2. Asks `gpt-4o-mini` to score the actual answer against the expected answer (1 = FAIL, 2 = PARTIAL, 3 = PASS)
3. Prints a report with the result and reason for each question

To run:
```bash
PYTHONPATH=. python eval/run_eval.py
```

Example result:
```
Average score: 3.0/3.0 (5 questions)
```
