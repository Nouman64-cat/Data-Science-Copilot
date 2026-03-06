"""
Data Science Autopilot Agent — Streamlit Dashboard
An autonomous AI agent that ingests CSV data, performs EDA,
generates visualizations, and trains ML models.
"""

import os
import glob
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

from agent.pipeline import create_agent_graph, run_agent_task, parse_model_results
from agent.prompts import EDA_GOAL, get_visualization_goal, get_model_training_goal

from ui.state import init_session_state, reset_pipeline_state
from ui.styles import apply_custom_styles
from ui.components import (
    render_header, render_stat_card, render_phase_card, 
    render_agent_steps, render_leaderboard, render_token_economy
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page Config & Styles
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Science Autopilot",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_custom_styles()
init_session_state()

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _start_pipeline() -> None:
    """Callback fired by the Run Autopilot button."""
    st.session_state.pipeline_running = True
    reset_pipeline_state()
    # Clean old plots before running
    os.makedirs("plots", exist_ok=True)
    for f in glob.glob("plots/*.png"):
        os.remove(f)

def get_total_tokens() -> dict:
    """Sum token usage across all phases."""
    tu = st.session_state.token_usage
    return {
        "prompt_tokens": sum(tu[p]["prompt_tokens"] for p in tu),
        "completion_tokens": sum(tu[p]["completion_tokens"] for p in tu),
        "total_tokens": sum(tu[p]["total_tokens"] for p in tu),
        "total_cost_usd": round(sum(tu[p]["total_cost_usd"] for p in tu), 6),
    }

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
render_header()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📁 Upload Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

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
        )

        st.markdown("---")
        if st.session_state.pipeline_running:
            st.button("⏳ Autopilot Running...", use_container_width=True, type="primary", disabled=True)
        else:
            st.button("🚀 Run Autopilot", use_container_width=True, type="primary", on_click=_start_pipeline)
    else:
        target_col = None

    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown("### 💰 Token Economy")
        totals = get_total_tokens()
        st.metric("Total Tokens", f"{totals['total_tokens']:,}")
        st.metric("Est. Cost", f"${totals['total_cost_usd']:.4f}")

        # Download best model
        model_path = os.path.join("models", "best_model.pkl")
        if os.path.exists(model_path):
            st.markdown("---")
            st.markdown("### 📦 Download Model")
            with open(model_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Best Model (.pkl)",
                    data=f,
                    file_name="best_model.pkl",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:0.72rem;'>"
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
    with col1: render_phase_card("📊", "Phase 1", "EDA & Cleaning", "Drop duplicates, impute missing values, encode categoricals, and summarize the data.")
    with col2: render_phase_card("📈", "Phase 2", "Visualization", "Correlation heatmaps, target distributions, and feature analysis plots generated automatically.")
    with col3: render_phase_card("🤖", "Phase 3", "Model Training", "Train multiple ML models, compare accuracy and F1 scores on a live leaderboard.")

else:
    df = st.session_state.df

    tab_data, tab_autopilot, tab_viz, tab_leaderboard, tab_tokens = st.tabs([
        "📋 Data Preview", "⚡ Autopilot", "📈 Visualizations", "🏆 Leaderboard", "💰 Token Economy"
    ])

    # ===========================================================
    # TAB 1: Data Preview
    # ===========================================================
    with tab_data:
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a: render_stat_card(f"{df.shape[0]:,}", "Rows")
        with col_b: render_stat_card(f"{df.shape[1]}", "Columns")
        with col_c: render_stat_card(f"{df.isnull().sum().sum():,}", "Missing Values")
        with col_d: render_stat_card(f"{df.duplicated().sum():,}", "Duplicates")

        st.markdown("")
        sub1, sub2 = st.tabs(["🔍 Raw Data", "📊 Statistics"])
        with sub1: st.dataframe(df, use_container_width=True, height=400)
        with sub2: st.dataframe(df.describe(), use_container_width=True)

    # ===========================================================
    # TAB 2: Autopilot Pipeline Execution
    # ===========================================================
    with tab_autopilot:
        if not st.session_state.eda_done and not st.session_state.pipeline_running:
            st.info("👈 Select a target column and click **Run Autopilot** in the sidebar to start.")

        if st.session_state.pipeline_running and target_col:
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
                        all_output = st.session_state.model_output + "".join([f"\n{s.get('output', '')}" for s in st.session_state.model_steps])
                        st.session_state.model_results = parse_model_results(all_output)

                        st.markdown(f"**Agent Summary:** {st.session_state.model_output[:1500]}")
                        model_status.update(label="✅ Phase 3: Model Training Complete", state="complete")
                    except Exception as e:
                        st.error(f"Model Training Error: {str(e)}")
                        model_status.update(label="❌ Phase 3: Model Training Failed", state="error")

            # Pipeline finished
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
                                st.image(plot_files[pi])
            else:
                st.info("No plot files found in the `plots/` directory.")
        else:
            st.info("📈 Visualizations will appear here after the autopilot runs.")

    # ===========================================================
    # TAB 4: Model Leaderboard
    # ===========================================================
    with tab_leaderboard:
        render_leaderboard(st.session_state.model_results, st.session_state.model_output)

    # ===========================================================
    # TAB 5: Token Economy
    # ===========================================================
    with tab_tokens:
        render_token_economy(get_total_tokens)
