"""
Data Science Autopilot Agent — Streamlit Dashboard
An autonomous AI agent that ingests CSV data, performs EDA,
generates visualizations, and trains ML models.
"""

import os
import glob
import time
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

from agent.pipeline import create_agent_graph, run_agent_task, parse_model_results
from agent.prompts import EDA_GOAL, get_visualization_goal, get_model_training_goal

load_dotenv()

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Science Autopilot",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .main-header .header-left h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header .header-left p {
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
        color: #b0b0cc;
        font-weight: 300;
    }

    /* Status pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 0.45rem 1.2rem;
        border-radius: 24px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.3px;
    }
    .status-idle {
        background: rgba(100, 100, 140, 0.2);
        color: #9090b0;
        border: 1px solid rgba(100, 100, 140, 0.35);
    }
    .status-running {
        background: rgba(0, 210, 255, 0.12);
        color: #00d2ff;
        border: 1px solid rgba(0, 210, 255, 0.35);
        animation: pulse 2s infinite;
    }
    .status-done {
        background: rgba(76, 175, 80, 0.12);
        color: #4caf50;
        border: 1px solid rgba(76, 175, 80, 0.35);
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(0, 210, 255, 0.25); }
        50% { box-shadow: 0 0 0 8px rgba(0, 210, 255, 0); }
    }

    /* Stat cards */
    .stat-card {
        background: linear-gradient(135deg, #1e1e2f, #2a2a40);
        border: 1px solid rgba(123, 47, 247, 0.25);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 24px rgba(123, 47, 247, 0.2);
    }
    .stat-card .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #7b2ff7;
        margin: 0;
    }
    .stat-card .stat-label {
        font-size: 0.78rem;
        color: #888;
        margin: 0.2rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Token card */
    .token-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(0, 210, 255, 0.2);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        text-align: center;
    }
    .token-card .token-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #00d2ff;
        margin: 0;
    }
    .token-card .token-label {
        font-size: 0.75rem;
        color: #7090a0;
        margin: 0.15rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Leaderboard header */
    .leaderboard-header {
        background: linear-gradient(135deg, #0f0c29, #302b63);
        padding: 0.9rem 1.3rem;
        border-radius: 12px 12px 0 0;
        color: white;
    }
    .leaderboard-header h3 {
        margin: 0;
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }

    /* Phase card */
    .phase-card {
        background: linear-gradient(135deg, #1e1e2f, #252540);
        border: 1px solid rgba(123, 47, 247, 0.15);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .phase-card h4 {
        margin: 0 0 0.3rem 0;
        color: #d0d0e8;
        font-weight: 600;
    }
    .phase-card p {
        margin: 0;
        color: #8888aa;
        font-size: 0.88rem;
    }

    /* Empty state */
    .empty-hero {
        text-align: center;
        padding: 4rem 2rem;
    }
    .empty-hero h2 {
        font-size: 1.8rem;
        font-weight: 600;
        color: #d0d0e8;
    }
    .empty-hero p {
        color: #8888aa;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
defaults = {
    "df": None,
    "df_clean": None,
    "eda_done": False,
    "viz_done": False,
    "model_done": False,
    "eda_output": "",
    "viz_output": "",
    "model_output": "",
    "model_results": None,
    "eda_steps": [],
    "viz_steps": [],
    "model_steps": [],
    "pipeline_running": False,
    "pipeline_done": False,
    "token_usage": {
        "eda": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
        "viz": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
        "model": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
    },
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def get_pipeline_status() -> tuple[str, str]:
    """Return (status_class, label) for the pipeline status pill."""
    if st.session_state.pipeline_running:
        return "status-running", "⚡ RUNNING"
    elif st.session_state.pipeline_done:
        return "status-done", "✅ COMPLETE"
    else:
        return "status-idle", "● IDLE"


def total_tokens() -> dict:
    """Sum token usage across all phases."""
    tu = st.session_state.token_usage
    return {
        "prompt_tokens": sum(tu[p]["prompt_tokens"] for p in tu),
        "completion_tokens": sum(tu[p]["completion_tokens"] for p in tu),
        "total_tokens": sum(tu[p]["total_tokens"] for p in tu),
        "total_cost_usd": round(sum(tu[p]["total_cost_usd"] for p in tu), 6),
    }


def render_agent_steps(steps: list[dict]):
    """Render the agent's intermediate steps (code + output) in expanders."""
    code_idx = 0
    for step in steps:
        code = step.get("code", "")
        output = step.get("output", "")
        if code:
            code_idx += 1
            with st.expander(f"🛠️ Code Block #{code_idx}", expanded=False):
                st.code(code, language="python")
        elif output:
            with st.expander(f"📤 Execution Output", expanded=False):
                st.text(str(output)[:3000])


def _start_pipeline():
    """Callback fired by the Run Autopilot button — sets running state before rerun."""
    st.session_state.pipeline_running = True
    st.session_state.pipeline_done = False


# ---------------------------------------------------------------------------
# Header with Status
# ---------------------------------------------------------------------------
status_class, status_label = get_pipeline_status()
st.markdown(f"""
<div class="main-header">
    <div class="header-left">
        <h1>🚀 Data Science Autopilot</h1>
        <p>Upload CSV → AI handles EDA, visualization, and model training</p>
    </div>
    <div class="status-pill {status_class}">{status_label}</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📁 Upload Data")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload any CSV file to get started",
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success(f"✅ **{uploaded_file.name}**  \n{df.shape[0]:,} rows × {df.shape[1]} cols")

    st.markdown("---")

    if st.session_state.df is not None:
        st.markdown("### 🎯 Target Column")
        target_col = st.selectbox(
            "Select the target for ML",
            options=st.session_state.df.columns.tolist(),
            index=len(st.session_state.df.columns) - 1,
            help="The column the models will predict",
        )

        st.markdown("---")

        if st.session_state.pipeline_running:
            st.button(
                "⏳ Autopilot Running...",
                use_container_width=True,
                type="primary",
                disabled=True,
            )
        else:
            st.button(
                "🚀 Run Autopilot",
                use_container_width=True,
                type="primary",
                on_click=_start_pipeline,
            )
    else:
        target_col = None

    # Token Economy Summary in sidebar
    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown("### 💰 Token Economy")
        totals = total_tokens()
        st.metric("Total Tokens", f"{totals['total_tokens']:,}")
        st.metric("Est. Cost", f"${totals['total_cost_usd']:.4f}")

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#555; font-size:0.72rem;'>"
        "Powered by GPT-4o + LangGraph</p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main Content
# ---------------------------------------------------------------------------
if st.session_state.df is None:
    # ---- Empty state ----
    st.markdown("""
    <div class="empty-hero">
        <h2>Welcome to Data Science Autopilot</h2>
        <p>Upload a CSV file from the sidebar to get started.<br>
        The AI agent will automatically clean your data, generate visualizations, and train ML models.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="phase-card">
            <h4>📊 Phase 1 — EDA & Cleaning</h4>
            <p>Drop duplicates, impute missing values, encode categoricals, and summarize the data.</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="phase-card">
            <h4>📈 Phase 2 — Visualization</h4>
            <p>Correlation heatmaps, target distributions, and feature analysis plots generated automatically.</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="phase-card">
            <h4>🤖 Phase 3 — Model Training</h4>
            <p>Train multiple ML models, compare accuracy and F1 scores on a live leaderboard.</p>
        </div>""", unsafe_allow_html=True)

else:
    df = st.session_state.df

    # ---- Tabbed Layout ----
    tab_data, tab_autopilot, tab_viz, tab_leaderboard, tab_tokens = st.tabs([
        "📋 Data Preview",
        "⚡ Autopilot",
        "📈 Visualizations",
        "🏆 Leaderboard",
        "💰 Token Economy",
    ])

    # ===========================================================
    # TAB 1: Data Preview
    # ===========================================================
    with tab_data:
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.markdown(f'<div class="stat-card"><p class="stat-value">{df.shape[0]:,}</p><p class="stat-label">Rows</p></div>', unsafe_allow_html=True)
        with col_b:
            st.markdown(f'<div class="stat-card"><p class="stat-value">{df.shape[1]}</p><p class="stat-label">Columns</p></div>', unsafe_allow_html=True)
        with col_c:
            st.markdown(f'<div class="stat-card"><p class="stat-value">{df.isnull().sum().sum():,}</p><p class="stat-label">Missing Values</p></div>', unsafe_allow_html=True)
        with col_d:
            st.markdown(f'<div class="stat-card"><p class="stat-value">{df.duplicated().sum():,}</p><p class="stat-label">Duplicates</p></div>', unsafe_allow_html=True)

        st.markdown("")
        sub1, sub2 = st.tabs(["🔍 Raw Data", "📊 Statistics"])
        with sub1:
            st.dataframe(df, use_container_width=True, height=400)
        with sub2:
            st.dataframe(df.describe(), use_container_width=True)

    # ===========================================================
    # TAB 2: Autopilot Pipeline
    # ===========================================================
    with tab_autopilot:
        if not st.session_state.eda_done and not st.session_state.pipeline_running:
            st.info("👈 Select a target column and click **Run Autopilot** in the sidebar to start.")

        # ---- Pipeline triggers when pipeline_running is True ----
        if st.session_state.pipeline_running and target_col:

            # Reset previous results on fresh run
            if not st.session_state.eda_done:
                for key in ["eda_done", "viz_done", "model_done",
                             "eda_output", "viz_output", "model_output",
                             "model_results", "eda_steps", "viz_steps", "model_steps"]:
                    st.session_state[key] = defaults[key]
                st.session_state.token_usage = {
                    "eda": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
                    "viz": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
                    "model": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
                }

                # Clean old plots
                os.makedirs("plots", exist_ok=True)
                for f in glob.glob("plots/*.png"):
                    os.remove(f)

            # Create the agent
            agent, python_tool = create_agent_graph(df)

            # ---- Phase 1: EDA ----
            with st.status("🔬 Phase 1: Exploratory Data Analysis & Cleaning", expanded=True) as eda_status:
                st.write("Agent is analyzing and cleaning your data...")
                try:
                    eda_result = run_agent_task(agent, EDA_GOAL)
                    st.session_state.eda_output = eda_result["output"]
                    st.session_state.eda_steps = eda_result["steps"]
                    st.session_state.token_usage["eda"] = eda_result["token_usage"]
                    st.session_state.eda_done = True

                    render_agent_steps(st.session_state.eda_steps)
                    st.markdown(f"**Agent Summary:** {st.session_state.eda_output[:1500]}")

                    if "df" in python_tool.globals:
                        st.session_state.df = python_tool.globals["df"]
                        st.session_state.df_clean = python_tool.globals["df"]

                    eda_status.update(label="✅ Phase 1: EDA Complete", state="complete")
                except Exception as e:
                    st.error(f"EDA Error: {str(e)}")
                    eda_status.update(label="❌ Phase 1: EDA Failed", state="error")

            # ---- Phase 2: Visualization ----
            if st.session_state.eda_done:
                with st.status("🎨 Phase 2: Generating Visualizations", expanded=True) as viz_status:
                    st.write("Agent is creating insightful charts...")
                    try:
                        viz_result = run_agent_task(agent, get_visualization_goal(target_col))
                        st.session_state.viz_output = viz_result["output"]
                        st.session_state.viz_steps = viz_result["steps"]
                        st.session_state.token_usage["viz"] = viz_result["token_usage"]
                        st.session_state.viz_done = True

                        render_agent_steps(st.session_state.viz_steps)
                        st.markdown(f"**Agent Summary:** {st.session_state.viz_output[:1500]}")
                        viz_status.update(label="✅ Phase 2: Visualizations Complete", state="complete")
                    except Exception as e:
                        st.error(f"Visualization Error: {str(e)}")
                        viz_status.update(label="❌ Phase 2: Visualization Failed", state="error")

            # ---- Phase 3: Model Training ----
            if st.session_state.eda_done:
                with st.status("🤖 Phase 3: Training ML Models", expanded=True) as model_status:
                    st.write("Agent is training and evaluating models...")
                    try:
                        model_result = run_agent_task(agent, get_model_training_goal(target_col))
                        st.session_state.model_output = model_result["output"]
                        st.session_state.model_steps = model_result["steps"]
                        st.session_state.token_usage["model"] = model_result["token_usage"]
                        st.session_state.model_done = True

                        render_agent_steps(st.session_state.model_steps)

                        # Parse results
                        all_output = st.session_state.model_output
                        for step in st.session_state.model_steps:
                            all_output += "\n" + step.get("output", "")
                        st.session_state.model_results = parse_model_results(all_output)

                        st.markdown(f"**Agent Summary:** {st.session_state.model_output[:1500]}")
                        model_status.update(label="✅ Phase 3: Model Training Complete", state="complete")
                    except Exception as e:
                        st.error(f"Model Training Error: {str(e)}")
                        model_status.update(label="❌ Phase 3: Model Training Failed", state="error")

            # Pipeline finished — update state and force rerun to refresh header/button
            st.session_state.pipeline_running = False
            st.session_state.pipeline_done = True
            st.rerun()

        # Show previous results if pipeline already ran
        elif st.session_state.eda_done:
            st.success("✅ Pipeline completed! Browse the tabs above for results.")
            with st.expander("🔬 Phase 1: EDA Summary", expanded=False):
                render_agent_steps(st.session_state.eda_steps)
                st.markdown(st.session_state.eda_output[:2000])
            if st.session_state.viz_done:
                with st.expander("🎨 Phase 2: Visualization Summary", expanded=False):
                    render_agent_steps(st.session_state.viz_steps)
                    st.markdown(st.session_state.viz_output[:2000])
            if st.session_state.model_done:
                with st.expander("🤖 Phase 3: Model Training Summary", expanded=False):
                    render_agent_steps(st.session_state.model_steps)
                    st.markdown(st.session_state.model_output[:2000])

    # ===========================================================
    # TAB 3: Visualizations
    # ===========================================================
    with tab_viz:
        if st.session_state.viz_done:
            plot_files = sorted(glob.glob("plots/*.png"))
            if plot_files:
                for idx in range(0, len(plot_files), 2):
                    cols = st.columns(2)
                    for j, col in enumerate(cols):
                        pi = idx + j
                        if pi < len(plot_files):
                            with col:
                                fname = os.path.basename(plot_files[pi]).replace("_", " ").replace(".png", "").title()
                                st.markdown(f"**{fname}**")
                                st.image(plot_files[pi], use_container_width=True)
            else:
                st.info("No plot files found in the `plots/` directory.")
        else:
            st.info("📈 Visualizations will appear here after the autopilot runs.")

    # ===========================================================
    # TAB 4: Model Leaderboard
    # ===========================================================
    with tab_leaderboard:
        if st.session_state.model_done:
            if st.session_state.model_results:
                results_df = pd.DataFrame(st.session_state.model_results)

                st.markdown("""
                <div class="leaderboard-header">
                    <h3>🏆 Model Performance Comparison</h3>
                </div>
                """, unsafe_allow_html=True)
                st.table(results_df)

                metric_cols = [c for c in results_df.columns if c != "Model"]
                if metric_cols:
                    first_metric = metric_cols[0]
                    try:
                        best_idx = results_df[first_metric].astype(float).idxmax()
                        best_model = results_df.loc[best_idx, "Model"]
                        best_score = results_df.loc[best_idx, first_metric]
                        st.success(f"🥇 **Best Model:** {best_model} — {first_metric} = **{best_score}**")
                    except Exception:
                        pass
            else:
                st.markdown("**Raw Agent Output:**")
                st.text(st.session_state.model_output[:3000])
        else:
            st.info("🏆 Model leaderboard will appear here after the autopilot runs.")

    # ===========================================================
    # TAB 5: Token Economy
    # ===========================================================
    with tab_tokens:
        if st.session_state.pipeline_done:
            totals = total_tokens()

            st.markdown("### 📊 Overall Token Usage")
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            with col_t1:
                st.markdown(f'<div class="token-card"><p class="token-value">{totals["prompt_tokens"]:,}</p><p class="token-label">Prompt Tokens</p></div>', unsafe_allow_html=True)
            with col_t2:
                st.markdown(f'<div class="token-card"><p class="token-value">{totals["completion_tokens"]:,}</p><p class="token-label">Completion Tokens</p></div>', unsafe_allow_html=True)
            with col_t3:
                st.markdown(f'<div class="token-card"><p class="token-value">{totals["total_tokens"]:,}</p><p class="token-label">Total Tokens</p></div>', unsafe_allow_html=True)
            with col_t4:
                st.markdown(f'<div class="token-card"><p class="token-value">${totals["total_cost_usd"]:.4f}</p><p class="token-label">Est. Cost (USD)</p></div>', unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("### 🔎 Per-Phase Breakdown")

            tu = st.session_state.token_usage
            breakdown_data = []
            phase_labels = {"eda": "EDA & Cleaning", "viz": "Visualization", "model": "Model Training"}
            for phase_key, label in phase_labels.items():
                p = tu[phase_key]
                breakdown_data.append({
                    "Phase": label,
                    "Prompt Tokens": f"{p['prompt_tokens']:,}",
                    "Completion Tokens": f"{p['completion_tokens']:,}",
                    "Total Tokens": f"{p['total_tokens']:,}",
                    "Est. Cost": f"${p['total_cost_usd']:.4f}",
                })
            st.table(pd.DataFrame(breakdown_data))
        else:
            st.info("💰 Token usage details will appear here after the autopilot runs.")
