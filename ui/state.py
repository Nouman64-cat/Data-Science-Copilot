"""
Session state initialization and management for the Streamlit dashboard.
"""

import streamlit as st

def init_session_state() -> None:
    """Initialize necessary session state variables if they don't exist."""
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

def reset_pipeline_state() -> None:
    """Reset the state for a fresh pipeline execution."""
    keys_to_reset = [
        "eda_done", "viz_done", "model_done",
        "eda_output", "viz_output", "model_output",
        "model_results", "eda_steps", "viz_steps", "model_steps"
    ]
    
    # Initialize session state first to be safe
    init_session_state()
    
    for key in keys_to_reset:
        st.session_state[key] = False if key.endswith("_done") else (None if key == "model_results" else ([] if key.endswith("_steps") else ""))
        
    st.session_state.token_usage = {
        "eda": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
        "viz": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
        "model": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "total_cost_usd": 0},
    }
    
    st.session_state.pipeline_done = False
