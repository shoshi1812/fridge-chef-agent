"""Creates the chat model.

The provider is chosen in .env with LLM_PROVIDER:
    gemini  -> Google Gemini  (needs GOOGLE_API_KEY)
    groq    -> Groq           (needs GROQ_API_KEY, has a free tier)
    openai  -> OpenAI         (needs OPENAI_API_KEY)
The rest of the project (graph, LangSmith) does not care which one is used.
"""

import os

from dotenv import load_dotenv

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
}


def get_llm():
    load_dotenv(override=True)
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model = os.getenv("LLM_MODEL")
    if not model and provider == "gemini":
        model = os.getenv("GEMINI_MODEL")      # older .env files
    model = model or DEFAULT_MODELS[provider]
    common = {"temperature": 0.7, "timeout": 60, "max_retries": 2}

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, **common)
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, **common)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, **common)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
