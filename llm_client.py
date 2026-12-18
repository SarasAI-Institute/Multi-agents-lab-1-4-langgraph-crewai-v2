"""
llm_client.py  –  Shared OpenAI client routed through the OpenRouter API.

Every framework skeleton imports get_client() from here so that all LLM
calls flow through a single point, giving you unified token-usage logging
in the OpenRouter dashboard.

Students do NOT modify this file.
"""

import os
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI

_client: OpenAI | None = None

# OpenRouter's OpenAI-compatible API. OPENROUTER_BASE_URL is an optional override
# (for example, a local mock server when running the tests offline).
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


def openrouter_kwargs() -> dict:
    """Connection settings shared by every framework in this lab.

    Pass them to any OpenAI-compatible client:
        ChatOpenAI(model=DEFAULT_MODEL, **openrouter_kwargs())   # LangGraph / LangChain
        LLM(model=DEFAULT_MODEL, **openrouter_kwargs())          # CrewAI
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. "
            "In Codespaces it is injected automatically as an org secret. "
            "Running locally? Copy .env.example to .env and add your key."
        )
    return {
        "api_key": api_key,
        "base_url": OPENROUTER_BASE_URL,
        "default_headers": {    }


def get_client() -> OpenAI:
    """Return a module-level OpenAI client that routes through OpenRouter.

    The client is created once and reused on subsequent calls (singleton).
    Requires the OPENROUTER_API_KEY environment variable to be set.
    """
    global _client
    if _client is None:
        _client = OpenAI(**openrouter_kwargs())
    return _client


# ---------------------------------------------------------------------------
# Convenience: default model names used throughout the lab.
# Change these here if you want to swap models globally.
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "openai/gpt-6-luna"
