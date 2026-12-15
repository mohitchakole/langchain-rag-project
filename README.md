# AI Customer Support Chatbot (RAG + Local Ollama)

This is a learning project for people building on a foundational LangChain course. It shows how a local Ollama chat model, local embeddings, a vector database (FAISS/Chroma), document loaders, a prompt template, message history, and a structured output parser work together in a Retrieval-Augmented Generation (RAG) application.

The chatbot answers customer questions in a Streamlit page using locally hosted LLMs via Ollama and your own company knowledge base (policies, FAQs, product manuals). It retrieves relevant document chunks before answering, remembers the current conversation, labels each question, and shows whether a human support agent is recommended.

## Project features

- **Local LLM & Embeddings:** Chat and generate vector embeddings locally using Ollama (no paid API keys required).
- **Knowledge Base Retrieval (RAG):** Loads support documents from a `data/` folder, splits them into chunks, and retrieves relevant context to ground answers and prevent hallucinations.
- **Session Memory:** Remembers earlier messages in the same Streamlit session.
- **Structured Output:** Labels each reply as `Billing`, `Refund`, `Technical Support`, `General Inquiry`, or `Other`, includes a confidence score (`0` to `1`), and indicates whether human support is recommended.
- **Source Citations:** Displays the source documents/chunks used to generate the answer.
- **Clear Chat:** Resets the conversation history in the sidebar.
- **Configuration Validation:** Displays clear setup instructions if Ollama is unreachable or `.env` settings (`OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`) are missing.

## Technology stack

- Python 3.11 or newer
- LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-ollama`)
- Ollama for locally hosted LLMs (`llama3.2`, `mistral`, etc.) and embedding models (`nomic-embed-text`)
- Vector Store (`faiss-cpu` or `chromadb`) for similarity search
- Streamlit for the web interface
- python-dotenv for environment configuration
- Pydantic for structured response parsing

Ollama is the sole model and embedding provider used by this project—everything runs 100% locally on your machine.

## Project folder structure

```text
LangChain-RAG-Customer-Support/
│
├── data/                       # Knowledge base files (.txt, .md, .pdf)
│   ├── refund_policy.md
│   └── faq.txt
│
├── vectorstore/                # Saved local vector index (generated on ingestion)
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── ingest.py
│   ├── retriever.py
│   ├── prompts.py
│   ├── memory.py
│   ├── chat.py
│   └── output_parser.py
│
├── app.py
├── test_integration.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`test_integration.py` is a small local check. It uses a fake model and mock retriever, so it does not require a running Ollama server.

## Explanation of each Python module

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit page. Draws the chat UI, triggers document ingestion if needed, sends user queries to `src/chat.py`, and displays the reply, intent, confidence, human-support flag, and retrieved sources. |
| `src/config.py` | Loads `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, and data/vectorstore paths from the `.env` file. |
| `src/models.py` | Initializes `ChatOllama` (with `temperature=0.2` for factual grounding) and `OllamaEmbeddings`. |
| `src/ingest.py` | Loads documents from `data/`, splits them using `RecursiveCharacterTextSplitter`, generates embeddings, and saves the local vector index to `vectorstore/`. |
| `src/retriever.py` | Loads the local vector index and returns a LangChain retriever configured for top-k similarity search. |
| `src/prompts.py` | Builds a `ChatPromptTemplate` containing system instructions, `{context}` (retrieved document chunks), `{chat_history}`, and `{input}` (the customer's question). |
| `src/memory.py` | Stores each session's `HumanMessage` and `AIMessage` objects using `InMemoryChatMessageHistory`. |
| `src/output_parser.py` | Defines the `SupportResponse` schema and uses `PydanticOutputParser` to parse the model's JSON output. |
| `src/chat.py` | Orchestrates the RAG pipeline: retrieves relevant docs, formats the prompt with context and history, invokes `ChatOllama`, and parses the structured response. |

## Prerequisites

Install these before you start:

1. **Python 3.11 or newer.** Python 3.11, 3.12, and 3.13 work with the packages in `requirements.txt`.
2. **Ollama installed locally.** Download and install Ollama from [https://ollama.com/download](https://ollama.com/download).
3. **A terminal.** On Windows, use PowerShell.

Check Python from PowerShell:

```powershell
py -3.11 --version
```

If that command says Python was not found, try:

```powershell
py -3 --version
```

If Python is missing, download it from [https://www.python.org/downloads/](https://www.python.org/downloads/) and check **Add python.exe to PATH** during setup.

### Pull the required Ollama models

Open PowerShell and download a chat model and an embedding model:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

Verify Ollama is running by checking `http://localhost:11434` in your browser or running `ollama list` in PowerShell.

## Installation instructions

Run the steps below from the project folder containing `app.py`.

### 1. Open the project folder

```powershell
cd "C:\path\to\LangChain-RAG-Customer-Support"
```

## Virtual environment setup

Create a virtual environment to isolate project dependencies:

```powershell
py -3.11 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once in the same window and re-run the activate command:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The prompt prefix should change to `(.venv)`.

## Dependency installation

With the virtual environment active, install the required libraries:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Ollama & environment configuration

Copy the example environment file and configure your local Ollama settings:

```powershell
copy .env.example .env
notepad .env
```

`.env.example` contains:

```text
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
OLLAMA_EMBED_MODEL=nomic-embed-text
```

Adjust `OLLAMA_MODEL` if you pulled a different local model (such as `mistral` or `qwen2.5`). Save the file.

Keep `.env` private; `.gitignore` already excludes it along with `vectorstore/`.

## Ingest knowledge base documents

Place your support policies, FAQs, or guides (`.txt`, `.md`, or `.pdf`) inside the `data/` folder, then build the local vector database:

```powershell
python -m src.ingest
```

This chunks your documents, creates embeddings via `nomic-embed-text`, and writes the searchable index to `vectorstore/`. Re-run this command whenever you add or edit files in `data/`.

## How to run the application

From the project folder, with the virtual environment active and Ollama running:

```powershell
python -m streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

Try asking a question grounded in your `data/` documents, such as:

```text
What is your return window for opened items?
```

The page displays the grounded reply, intent label, confidence score, human-support recommendation, and the source chunks retrieved from your knowledge base. Use **Clear Chat** in the sidebar to reset the session.

Stop the app from the terminal with `Ctrl+C`.

### Full Windows command list

```powershell
cd "C:\path\to\LangChain-RAG-Customer-Support"
ollama pull llama3.2
ollama pull nomic-embed-text
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
python -m src.ingest
python -m streamlit run app.py
```

## How the RAG & LangChain components interact

Here is the lifecycle of one customer message:

1. **User Input:** You enter a question in `app.py`. Streamlit stores chat history in `st.session_state`.
2. **History Lookup:** `src/chat.py` fetches prior `HumanMessage` and `AIMessage` turns from `src/memory.py`.
3. **Retrieval:** `src/retriever.py` embeds your question with `OllamaEmbeddings` and searches `vectorstore/` for the top matching document chunks.
4. **Prompt Assembly:** `src/prompts.py` populates a `ChatPromptTemplate` with:
   - `SystemMessage`: Support guidelines, instructions to answer strictly from the provided context, and JSON formatting rules.
   - `{context}`: The retrieved knowledge base chunks.
   - `{chat_history}`: Prior conversation messages.
   - `HumanMessage`: Your current question.
5. **Generation:** `src/models.py` passes the prompt into `ChatOllama` via an LCEL `RunnableSequence` (`prompt | model`).
6. **Structured Parsing:** `src/output_parser.py` converts the model's JSON string into a `SupportResponse` object (`response`, `intent`, `confidence`, `requires_human_support`). If parsing fails, a safe fallback response is returned.
7. **Memory & Display:** `src/memory.py` records the turn, and `app.py` renders the reply, metadata badges, and source document references.

## Run the local checks

`test_integration.py` verifies syntax, imports, config loading, document chunking, prompt formatting, memory, structured parsing, and an end-to-end mocked RAG turn without needing Ollama running:

```powershell
python test_integration.py
```

A successful run prints `All local integration checks passed.`

## Troubleshooting

**The app says it cannot connect to Ollama.**  
Ensure the Ollama desktop app or service is running (`ollama serve`) and that `OLLAMA_URL` in `.env` matches `http://localhost:11434`.

**Model not found error.**  
Verify you pulled both the chat and embedding models listed in `.env` by running `ollama list`. If missing, run `ollama pull llama3.2` and `ollama pull nomic-embed-text`.

**The chatbot says it doesn't know the answer to policy questions.**  
Make sure you placed documents inside `data/` and ran `python -m src.ingest` before starting Streamlit.

**`pip` says `WinError 206` or the filename is too long.**  
Create the virtual environment in a shorter path on Windows:

```powershell
py -3.11 -m venv C:\venvs\rag-customer-support
C:\venvs\rag-customer-support\Scripts\Activate.ps1
cd "C:\path\to\LangChain-RAG-Customer-Support"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```