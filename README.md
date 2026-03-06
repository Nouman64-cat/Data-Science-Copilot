# Data Science Autopilot Agent

An autonomous AI-powered agent that ingests raw CSV data, performs exploratory data analysis, generates visualizations, and trains machine learning models — all through a conversational Streamlit dashboard.

## Features

- **CSV Ingestion** — Upload any CSV file and instantly preview the data with summary statistics
- **Automated EDA** — The agent cleans data by dropping duplicates, imputing missing values, and encoding categorical features
- **Smart Visualizations** — Automatically generates distribution plots, correlation heatmaps, and feature analysis charts
- **Model Training** — Trains multiple ML models (Random Forest, Logistic Regression, and more), then compares their performance
- **Model Leaderboard** — Side-by-side comparison table of accuracy and F1 scores across all trained models
- **Live Thought Stream** — Watch the agent reason, write code, and execute it in real time
- **Error Recovery** — If code fails, the agent reads the error and automatically rewrites a fix

## Tech Stack

| Layer           | Technology                            |
|-----------------|---------------------------------------|
| Frontend        | Streamlit                             |
| Orchestration   | LangChain (ReAct Agent)               |
| LLM             | OpenAI GPT-4o                         |
| Data            | Pandas, NumPy                         |
| ML              | Scikit-learn                          |
| Visualization   | Matplotlib, Seaborn                   |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nouman64-cat/Data-Science-Copilot.git
cd Data-Science-Copilot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-api-key-here
```

### 5. Run the application

```bash
streamlit run app.py
```

## Usage

1. Open the Streamlit app in your browser (default: `http://localhost:8501`)
2. Upload a CSV file using the sidebar
3. Select the target column for machine learning
4. Click **Run Autopilot** and watch the agent work through EDA, visualization, and model training
5. Review the model leaderboard and generated plots

## Project Structure

```
Data-Science-Copilot/
├── app.py                 # Streamlit dashboard entry point
├── agent/
│   ├── __init__.py
│   ├── prompts.py         # System prompt and goal templates
│   ├── tools.py           # Python REPL tool configuration
│   └── pipeline.py        # LangChain ReAct agent orchestration
├── plots/                 # Auto-generated visualizations (gitignored)
├── requirements.txt
├── .env                   # API keys (gitignored)
└── README.md
```

## License

MIT
