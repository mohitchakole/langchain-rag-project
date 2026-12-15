"""
This module creates the Ollama chat model used by the chatbot.
Model setup stays in this one place so the rest of the app
can request replies without repeating the configuration.
"""

from langchain_ollama import ChatOllama

from src.config import get_ollama_model, get_ollama_url


def create_chat_model() -> ChatOllama:
    """
    Creates the Ollama chat model from the values in the env/.env file.
    Input: none. The base URL and model name come from the configuration module.
    Output: a ChatOllama object that can generate customer-support replies.
    """
    # The URL and model name are read from the environment.
    # They are not written in this file.
    # temperature=0.3 keeps support replies steady.
    return ChatOllama(
        model=get_ollama_model(),
        base_url=get_ollama_url(),
        temperature=0.3,
    )
