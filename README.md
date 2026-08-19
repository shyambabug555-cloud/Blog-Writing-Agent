# Blog Writing Agent (BWA)

An agentic blog writing pipeline built with **LangGraph**, **LangChain**, and **Streamlit**. Given a topic, it automatically routes, researches, plans, writes, and illustrates a full technical blog post.

## Architecture

```
Router → (Research?) → Orchestrator → Workers (parallel) → Reducer → Images
```

| Node | Description |
|------|-------------|
| **Router** | Decides if web research is needed (`closed_book` / `hybrid` / `open_book`) |
| **Research** | Fetches evidence via Tavily search API |
| **Orchestrator** | Generates a structured blog plan (5–9 sections) |
| **Workers** | Writes each section in parallel using fan-out |
| **Reducer** | Merges sections, plans images, generates and embeds them |

## Project Structure

```
├── bwa_backend.py       # LangGraph pipeline (graph nodes, schemas, image generation)
├── bwa_frontend.py      # Streamlit UI
├── 1_bwa_basic.ipynb    # Prototype notebook (basic orchestrator → worker → reducer)
├── images/              # Generated blog images (auto-created at runtime)
├── .env                 # API keys (not committed)
└── .gitignore
```

## Prerequisites

- Python 3.11+
- Virtual environment (`myenv/`)

## Setup

1. Clone the repo and activate the virtual environment:
   ```bash
   myenv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install langgraph langchain-openai langchain-core langchain-tavily streamlit pillow huggingface_hub python-dotenv pandas
   ```

3. Create a `.env` file with your API keys:
   ```
   OPENROUTER_API_KEY=<your_openrouter_key>
   TAVILY_API_KEY=<your_tavily_key>
   HF_TOKEN=<your_huggingface_token>
   ```

## Usage

### Streamlit UI
```bash
streamlit run bwa_frontend.py
```

Enter a topic, pick an "as-of" date, and click **Generate Blog**. The UI shows:
- **Plan** — structured outline with tasks
- **Evidence** — research sources (when research mode is active)
- **Markdown Preview** — rendered blog with images
- **Images** — generated diagrams
- **Past Blogs** — reload previously generated `.md` files
- **Logs** — streaming graph events

### Backend only
```bash
python bwa_backend.py
```

## Research Modes

| Mode | When used | Recency window |
|------|-----------|----------------|
| `closed_book` | Evergreen concepts | N/A |
| `hybrid` | Evergreen + recent examples | 45 days |
| `open_book` | News / weekly roundups | 7 days |

## Image Generation

Images are generated via **Hugging Face Inference API** using `black-forest-labs/FLUX.1-schnell` and saved to the `images/` directory. Up to 3 diagrams per blog post.

## Output

Generated blogs are saved as `.md` files in the working directory. The Streamlit UI also provides download buttons for the markdown file and a bundled ZIP (markdown + images).
