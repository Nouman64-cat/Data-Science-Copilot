"""
Centralized CSS styles and Markdown injection for the Streamlit dashboard.
"""

import streamlit as st

def apply_custom_styles() -> None:
    """Inject the custom CSS theme into the Streamlit app layout."""
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #ffffff, #f0f4f8);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: #1e293b;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .main-header .header-left h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        background: linear-gradient(90deg, #0ea5e9, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header .header-left p {
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
        color: #64748b;
        font-weight: 400;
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
        background: #ffffff;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 15px rgba(0,0,0,0.05);
    }
    .stat-card .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #6366f1;
        margin: 0;
    }
    .stat-card .stat-label {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0.2rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Token card */
    .token-card {
        background: #ffffff;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .token-card .token-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0ea5e9;
        margin: 0;
    }
    .token-card .token-label {
        font-size: 0.75rem;
        color: #64748b;
        margin: 0.15rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Leaderboard header */
    .leaderboard-header {
        background: linear-gradient(135deg, #f8fafc, #f1f5f9);
        padding: 0.9rem 1.3rem;
        border-radius: 12px 12px 0 0;
        color: #1e293b;
        border: 1px solid rgba(0,0,0,0.05);
        border-bottom: none;
    }
    .leaderboard-header h3 {
        margin: 0;
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border-right: 1px solid rgba(0,0,0,0.05);
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #334155;
    }

    /* Phase card */
    .phase-card {
        background: #ffffff;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .phase-card h4 {
        margin: 0 0 0.3rem 0;
        color: #1e293b;
        font-weight: 600;
    }
    .phase-card p {
        margin: 0;
        color: #64748b;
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
        color: #1e293b;
    }
    .empty-hero p {
        color: #64748b;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)
