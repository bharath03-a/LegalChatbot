# LegalRAG - Deep Legal Research Agent

A sophisticated legal research assistant powered by Google Gemini and LangGraph that combines document analysis, case law research, and statutory analysis to provide comprehensive legal insights.

![LegalRAG Interface](img/1.png)

## Architecture

The system uses a multi-agent approach with the following components:

- **DocumentAnalyst**: Analyzes uploaded legal documents using RAG (Retrieval-Augmented Generation)
- **CaseLawAnalyst**: Researches relevant case law and legal precedents
- **StatutoryAnalyst**: Identifies applicable statutes and regulations
- **Supervisor**: Orchestrates the workflow and manages agent coordination
- **MemoWriter**: Synthesizes findings into comprehensive legal memos

## Prerequisites

- Python 3.13+
- Google Gemini API key
- Tavily API key

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/bharath03-a/LegalChatbot.git
   cd LegalChatbot
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Set up environment variables**:
   ```bash
   cp env.example .env
   ```
   
   Edit `.env` and add your API keys:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

## Usage

1. **Start the application**:
   ```bash
   uv run streamlit run main.py
   ```

2. **Access the web interface**:
   - Open your browser to `http://localhost:8501`
   - Upload legal documents (PDF, TXT, MD) in the sidebar
   - Create a knowledge base from your documents
   - Enter your legal research query in the chat interface

3. **Monitor the workflow**:
   - Watch real-time agent execution in the workflow trace
   - See each agent's analysis and findings
   - Review the final comprehensive legal memo

## Configuration

### Environment Variables

- `GEMINI_API_KEY`: Your Google Gemini API key
- `TAVILY_API_KEY`: Your Tavily search API key

### Model Configuration

The system uses:
- **LLM**: Google Gemini 1.5 Flash
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Store**: FAISS for document retrieval

## Project Structure

```
LegalRAG/
├── main.py              # Main application file
├── pyproject.toml       # Project dependencies
├── README.md           # This file
├── env.example         # Environment variables template
├── img/                # Screenshots and images
└── uv.lock            # Dependency lock file
```

## Updates

Stay updated with the latest features and improvements by regularly pulling from the main branch.
