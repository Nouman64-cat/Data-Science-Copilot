"""
Python REPL tool configuration for the Data Science Autopilot Agent.
Provides a sandboxed execution environment with the DataFrame pre-loaded.
"""

import os
import pandas as pd
import numpy as np
from langchain_experimental.tools import PythonAstREPLTool


def get_python_tool(df: pd.DataFrame) -> PythonAstREPLTool:
    """
    Create a PythonAstREPLTool with the user's DataFrame and approved
    libraries pre-loaded into the execution namespace.
    """
    # Ensure plots directory exists
    os.makedirs("plots", exist_ok=True)

    # Build the global namespace with approved libraries and the user's data
    global_ns = {
        "df": df,
        "pd": pd,
        "np": np,
    }

    tool = PythonAstREPLTool(
        globals=global_ns,
        name="python_repl",
        description=(
            "A Python REPL. Use this to execute Python code for data analysis, "
            "visualization, and machine learning. The DataFrame is available as `df`. "
            "Libraries available: pandas (pd), numpy (np). "
            "You can also import matplotlib.pyplot, seaborn, and sklearn as needed. "
            "Always print() your results so they are visible."
        ),
    )

    return tool
