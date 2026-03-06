"""
LangGraph ReAct agent orchestration for the Data Science Autopilot.
Uses the modern langgraph.prebuilt.create_react_agent API.
Includes OpenAI token usage tracking.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.callbacks.openai_info import OpenAICallbackHandler
from langgraph.prebuilt import create_react_agent
import pandas as pd

from agent.tools import get_python_tool
from agent.prompts import SYSTEM_PROMPT


load_dotenv()


def create_agent_graph(df: pd.DataFrame):
    """
    Create a LangGraph ReAct agent with the Python REPL tool and system prompt.

    Args:
        df: The user's uploaded DataFrame.

    Returns:
        A compiled LangGraph agent and the python tool reference.
    """
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

    python_tool = get_python_tool(df)
    tools = [python_tool]

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )

    return agent, python_tool


def run_agent_task(agent, goal: str) -> dict:
    """
    Run the agent with a given goal and return the result with token usage.

    Args:
        agent: The compiled LangGraph agent.
        goal: The task description / goal for the agent.

    Returns:
        Dictionary with 'output', 'steps', and 'token_usage'.
    """
    steps = []
    final_output = ""

    cb = OpenAICallbackHandler()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": goal}]},
        config={"recursion_limit": 50, "callbacks": [cb]},
    )

    messages = result.get("messages", [])

    for msg in messages:
        msg_type = getattr(msg, "type", None)

        if msg_type == "tool":
            steps.append({
                "tool_name": getattr(msg, "name", "python_repl"),
                "output": msg.content,
            })
        elif msg_type == "ai":
            tool_calls = getattr(msg, "tool_calls", [])
            if tool_calls:
                for tc in tool_calls:
                    code = tc.get("args", {}).get("query", "")
                    if not code:
                        code = str(tc.get("args", {}))
                    steps.append({
                        "tool_name": tc.get("name", "python_repl"),
                        "code": code,
                    })
            elif msg.content:
                final_output = msg.content

    token_usage = {
        "prompt_tokens": cb.prompt_tokens,
        "completion_tokens": cb.completion_tokens,
        "total_tokens": cb.total_tokens,
        "total_cost_usd": round(cb.total_cost, 6),
    }

    return {
        "output": final_output,
        "steps": steps,
        "token_usage": token_usage,
    }


def parse_model_results(output: str) -> list[dict] | None:
    """
    Parse the MODEL_RESULTS markers from agent output into a list of dicts.

    Returns:
        List of dicts like [{"Model": "RF", "Accuracy": 0.95, "F1 Score": 0.94}]
        or None if markers not found.
    """
    if "MODEL_RESULTS_START" not in output:
        return None

    try:
        block = output.split("MODEL_RESULTS_START")[1].split("MODEL_RESULTS_END")[0]
        lines = [l.strip() for l in block.strip().split("\n") if l.strip() and "|" in l]

        if len(lines) < 2:
            return None

        results = []
        for line in lines[1:]:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 5:
                row = {
                    "Model": parts[0],
                    parts[1]: _safe_float(parts[2]),
                    parts[3]: _safe_float(parts[4]),
                }
                results.append(row)

        return results if results else None
    except Exception:
        return None


def _safe_float(val: str) -> float | str:
    """Try to convert to float, return original string on failure."""
    try:
        return round(float(val), 4)
    except (ValueError, TypeError):
        return val
