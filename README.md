# AI Tutor Agent — Multimodal RAG Learning Assistant

**An AI-powered learning assistant that transforms PDFs and educational videos into an interactive, context-aware tutoring experience using Multimodal Retrieval-Augmented Generation (RAG).**

AI Tutor Agent is a multimodal educational assistant designed to help learners understand their study materials through natural-language conversations. It combines document retrieval, video transcription, semantic search, and Large Language Models to generate answers grounded in uploaded learning resources.

Instead of relying only on general LLM knowledge, the system retrieves relevant information from user-provided materials and uses that context to generate more relevant answers.

---

## Key Features

- **Multimodal Learning:** Work with educational PDFs and video content through a unified learning interface.
- **Retrieval-Augmented Generation:** Retrieve relevant document and transcript context before generating answers.
- **PDF Processing:** Extract text and page-level information from uploaded PDF documents.
- **Video Transcription:** Convert video audio into text using Whisper.cpp and FFmpeg.
- **Semantic Search:** Generate embeddings using Sentence Transformers and retrieve relevant content from ChromaDB.
- **Context-Aware Question Answering:** Ask questions about uploaded learning materials and receive grounded responses.
- **Source Citations:** Display contextual references alongside generated answers.
- **Multiple LLM Providers:** Support local inference through llama.cpp or Ollama, with optional Google Gemini integration.
- **Interactive Learning Workspace:** Use a split-screen interface with a chat experience, video player, and PDF viewer.

## Architecture

The application follows a frontend-backend architecture with separate ingestion, retrieval, embedding, and inference components.

![AI Tutor Agent Architecture](architecture.drawio.png)

### Architecture Components

| Layer | Components | Responsibility |
|---|---|---|
| Frontend | Next.js 16, React 19 | Interactive learning workspace |
| Backend | FastAPI | API endpoints and application logic |
| Video Processing | Whisper.cpp, FFmpeg | Audio extraction and transcription |
| Document Processing | PDF text and page extractor | Extract learning content from PDFs |
| Embedding | Sentence Transformers | Convert text into semantic embeddings |
| Vector Database | ChromaDB | Store and retrieve vector representations |
| RAG Engine | Retrieval pipeline | Retrieve relevant context for questions |
| LLM Inference | llama.cpp, Ollama, Gemini | Generate context-aware answers |

### RAG Workflow

```text
       Learning Materials
          /         \
         /           \
       PDFs          Videos
        |               |
        v               v
   PDF Extraction   Audio Extraction
                        |
                        v
                  Whisper.cpp
                  Transcription
        |               |
        +-------+-------+
                |
                v
          Text Processing
                |
                v
        Sentence Transformers
                |
                v
          ChromaDB Vector Store
                |
                v
          User Question
                |
                v
         Semantic Retrieval
                |
                v
       Retrieved Context
                |
                v
          LLM Inference
                |
                v
       Contextual Answer
          + Citations
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend Framework | Next.js 16 |
| UI Library | React 19 |
| Backend Framework | FastAPI |
| RAG Architecture | Retrieval-Augmented Generation |
| Embedding Model | Sentence Transformers |
| Embedding Model Name | `all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Speech Recognition | Whisper.cpp |
| Media Processing | FFmpeg |
| Local LLM Inference | llama.cpp, Ollama |
| Cloud LLM | Google Gemini API |
| Version Control | Git, GitHub |

## Project Structure

```text
ai-tutor-agent/
│
├── backend/
│   ├── ...                 # API, RAG, document and media processing
│   └── ...
│
├── frontend/
│   ├── ...                 # Next.js application and UI
│   └── ...
│
├── architecture.drawio
├── architecture.drawio.png
├── Multimodal_demo.mp4
├── .env.example
├── .gitignore
└── LICENSE
```

## Getting Started

### Prerequisites

Install the following tools before running the application:

- Python 3.10+ (use the version supported by the backend dependencies)
- Node.js and npm
- FFmpeg
- Git
- A local LLM runtime such as Ollama or llama.cpp, or a Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/yashpandey2409/ai-tutor-agent.git
cd ai-tutor-agent
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

The example configuration includes:

```dotenv
LLM_BASE_URL="http://127.0.0.1:8080/v1"

# Optional: Google Gemini API
# GEMINI_API_KEY="your-gemini-api-key"

# Optional: Speech-to-text configuration
# WHISPER_CLI="./backend/speech2text/whisper.cpp/build/bin/whisper-cli"
# STT_MODEL_PATH="./backend/models/zero-stt-hinglish/ggml-model.bin"
# TRANSCRIPTION_SCRIPT_PATH="./backend/speech2text/transcribe.sh"
```

Configure the LLM endpoint and optional API credentials according to your selected inference provider.

### 3. Set Up the Backend

Navigate to the backend directory:

```bash
cd backend
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install the backend dependencies using the dependency manifest provided in the backend directory.

### 4. Set Up the Frontend

Open a separate terminal:

```bash
cd frontend
npm install
```

Start the frontend using the development script defined in `package.json`.

### 5. Run the Application

Start the backend and frontend in separate terminals using their respective project entry points and development commands.

Configure the frontend API endpoint to point to the running FastAPI backend.

> Refer to the backend and frontend project configuration for the exact startup commands and required environment variables.

---

## Core Engineering Concepts

This project brings together several important AI engineering concepts:

- **RAG Pipeline Design:** Connecting ingestion, chunking, embedding, retrieval, and generation.
- **Multimodal Data Processing:** Handling documents and video-derived transcripts.
- **Semantic Retrieval:** Using vector embeddings to identify contextually relevant information.
- **LLM Integration:** Supporting both local and API-based inference.
- **Grounded Generation:** Using retrieved learning materials to inform generated responses.
- **Full-Stack AI Development:** Integrating a Python backend with a modern React-based frontend.

## Future Improvements

- [ ] Add automated RAG evaluation and benchmarking.
- [ ] Improve retrieval quality with hybrid search and reranking.
- [ ] Support additional document and media formats.
- [ ] Add conversational memory across learning sessions.
- [ ] Introduce personalized learning paths and quizzes.
- [ ] Add user authentication and learning progress tracking.
- [ ] Containerize the application using Docker.
- [ ] Deploy the application with scalable inference infrastructure.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Yash Pandey**

- GitHub: [@yashpandey2409](https://github.com/yashpandey2409)
- Project: [AI Tutor Agent](https://github.com/yashpandey2409/ai-tutor-agent)

---

**AI Tutor Agent — Making educational content interactive, searchable, and accessible through multimodal AI.**
