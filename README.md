# AI Market Research & Strategy Engine

An AI-powered market research and strategy generation application built with Python, Streamlit, Gemini API, and Retrieval-Augmented Generation (RAG).

The platform automates a structured market research workflow, transforming research questions into evidence-backed insights, competitor observations, market signals, and strategic recommendations.

## Project Overview

The AI Market Research & Strategy Engine uses a multi-agent workflow to automate key stages of market research, from research planning and web discovery to evidence validation and report generation.

It is designed to support market research, competitor analysis, industry trend monitoring, and market-entry strategy development.

## Key Features

- **Research Planning:** Breaks complex research questions into structured research tasks.
- **Web Discovery:** Searches for relevant information and collects source pages.
- **Evidence Extraction:** Extracts structured claims and supporting excerpts from research sources.
- **Evidence Validation:** Evaluates evidence for credibility, recency, duplication, and potential conflicts.
- **Insight Aggregation:** Organizes validated evidence into meaningful research themes.
- **AI Report Generation:** Produces structured market research and strategy reports.
- **RAG-Based Retrieval:** Retrieves relevant information from research documents and previously validated findings.
- **Research Memory:** Stores validated findings for reuse in future research tasks.
- **Evidence Review:** Allows users to inspect accepted, flagged, and rejected evidence.
- **Report Export:** Downloads generated research briefs in Markdown format.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| AI / LLM | Google Gemini API |
| Framework | LangChain is not required by the current implementation |
| RAG | Custom embedding and similarity retrieval |
| Data Processing | Python |
| Web Search | Tavily, Gemini Grounding, Google Search |
| Text Extraction | BeautifulSoup, Requests |

## System Architecture

The application follows a six-stage research workflow:

1. Research Planning
2. Web Browsing and Source Collection
3. Evidence Extraction
4. Evidence Validation
5. Insight Aggregation
6. Strategy Report Generation

```text
Research Question
       |
       v
  Planner Agent
       |
       v
  Browser Agent
       |
       v
 Extractor Agent
       |
       v
 Validator Agent
       |
       v
 Aggregator Agent
       |
       v
 Report Writer
       |
       v
Strategy Research Brief
```

## Project Structure

```text
McKinsey-AI-Market-Research-Strategy-Engine/
│
├── agents/
│   ├── planner.py
│   ├── browser.py
│   ├── extractor.py
│   ├── validator.py
│   ├── aggregator.py
│   └── report_writer.py
│
├── utils/
│   ├── llm_client.py
│   ├── memory.py
│   ├── models.py
│   ├── rag_store.py
│   ├── search.py
│   └── __init__.py
│
│
├── app.py
├── check_search.py
├── requirements.txt
├── .env.example
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shubham444das-cpu/McKinsey-AI-Market-Research-Strategy-Engine.git
```

### 2. Navigate to the project

```bash
cd McKinsey-AI-Market-Research-Strategy-Engine
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_MODEL_FALLBACK=gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-2
SEARCH_PROVIDER=auto
```

Never commit your API key or `.env` file to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

Open the application at:

`http://localhost:8501`

## Application Modules

### 1. Research Intake Console
Submit research questions, define market and geography, specify competitors, and select research depth.

### 2. Agent Workflow Monitor
Track the execution of research agents and inspect sources, evidence, themes, and execution logs.

### 3. Evidence Review Panel
Review extracted claims, source excerpts, confidence scores, validation notes, and rejected evidence.

### 4. Strategy Brief Builder
Generate structured reports containing:
- Executive Summary
- Key Findings
- Market Signals
- Competitor Observations
- Strategic Implications
- Recommendations
- Evidence Appendix

## Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Open https://share.streamlit.io/
3. Connect your GitHub repository.
4. Select the `main` branch.
5. Set the main file path to `app.py`.
6. Add your Gemini API key under Streamlit Secrets.
7. Deploy the application.

## Configuration

Supported search providers:

- `auto` (Tavily if `TAVILY_API_KEY` is set, then googlesearch, then Gemini)
- `tavily`
- `gemini`
- `googlesearch`

Provider availability depends on API quota and network access.

---

If you find this project useful, consider giving the repository a star.
