"""
Reusable Streamlit UI component renderers.
Adheres to DRY principles by separating structure from layout orchestration.
"""

import streamlit as st
import pandas as pd


def get_pipeline_status() -> tuple[str, str]:
    """Return (status_class, label) for the pipeline status pill."""
    if st.session_state.pipeline_running:
        return "status-running", "⚡ RUNNING"
    elif st.session_state.pipeline_done:
        return "status-done", "✅ COMPLETE"
    else:
        return "status-idle", "● IDLE"


def render_header() -> None:
    """Render the main application header with the dynamic status pill."""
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


def render_stat_card(value: str | int, label: str) -> None:
    """Render a statistical card displaying a large number and a label."""
    st.markdown(
        f'<div class="stat-card"><p class="stat-value">{value}</p><p class="stat-label">{label}</p></div>',
        unsafe_allow_html=True
    )


def render_phase_card(icon: str, phase: str, title: str, description: str) -> None:
    """Render a descriptive card explaining a pipeline phase."""
    st.markdown(f"""
    <div class="phase-card">
        <h4>{icon} {phase} — {title}</h4>
        <p>{description}</p>
    </div>""", unsafe_allow_html=True)


def render_agent_steps(steps: list[dict]) -> None:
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


def render_leaderboard(model_results: list[dict] | None, raw_output: str) -> None:
    """Render the parsed model performance leaderboard or fallback to raw output."""
    if st.session_state.model_done:
        if model_results:
            results_df = pd.DataFrame(model_results)

            st.markdown("""
            <div class="leaderboard-header">
                <h3>🏆 Model Performance Comparison</h3>
            </div>
            """, unsafe_allow_html=True)
            st.table(results_df)

            # Highlight the best model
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
            st.text(raw_output[:3000])
    else:
        st.info("🏆 Model leaderboard will appear here after the autopilot runs.")


def render_token_economy(total_tokens_fn) -> None:
    """Render the token economy cards and per-phase breakdown table."""
    if st.session_state.pipeline_done:
        totals = total_tokens_fn()

        st.markdown("### 📊 Overall Token Usage")
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        
        def _token_card(val: str, label: str) -> str:
            return f'<div class="token-card"><p class="token-value">{val}</p><p class="token-label">{label}</p></div>'

        with col_t1: st.markdown(_token_card(f"{totals['prompt_tokens']:,}", "Prompt Tokens"), unsafe_allow_html=True)
        with col_t2: st.markdown(_token_card(f"{totals['completion_tokens']:,}", "Completion Tokens"), unsafe_allow_html=True)
        with col_t3: st.markdown(_token_card(f"{totals['total_tokens']:,}", "Total Tokens"), unsafe_allow_html=True)
        with col_t4: st.markdown(_token_card(f"${totals['total_cost_usd']:.4f}", "Est. Cost (USD)"), unsafe_allow_html=True)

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
