"""
This module loads the chatbot settings from environment variables.
It reads the Ollama URL and model name so the rest of the app
can use them without writing configuration details into the Python files.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# This file lives in src/, so the project folder is one level up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Point to the .env file inside your separate 'env' folder.
ENV_FILE_PATH = PROJECT_ROOT / ".env"

# load_dotenv copies KEY=VALUE lines from env/.env into the process environment.
# If a variable is already set in the terminal, that existing value is kept.
load_dotenv(ENV_FILE_PATH)


class ConfigurationError(Exception):
    """
    Raised when a required setting in the env/.env file is missing.
    The Streamlit page catches it and shows the setup steps.
    """


def get_ollama_url() -> str:
    """
    Returns the Ollama server URL loaded from the environment.
    Input: none. The value comes from OLLAMA_URL in the env/.env file.
    Output: the Ollama URL string. Raises ConfigurationError when it is missing.
    """
    ollama_url = os.getenv("OLLAMA_URL", "").strip()

    if ollama_url == "":
        raise ConfigurationError(
            "The Ollama URL is missing.\n\n"
            "The app reads OLLAMA_URL from a file named .env inside the 'env' folder.\n\n"
            "How to set it up:\n\n"
            "1. Create a folder named `env` in the project folder.\n\n"
            "2. Inside the `env` folder, create a file named `.env`.\n\n"
            "3. Open `env/.env` in a text editor and add: `OLLAMA_URL=http://localhost:11434`\n\n"
            "4. Save the file.\n\n"
            "5. Stop the app and start it again with: `streamlit run app.py`"
        )

    return ollama_url


def get_ollama_model() -> str:
    """
    Returns the Ollama model name loaded from the environment.
    Input: none. The value comes from OLLAMA_MODEL in the env/.env file.
    Output: the model name. Raises ConfigurationError when it is missing.
    """
    model_name = os.getenv("OLLAMA_MODEL", "").strip()

    if model_name == "":
        raise ConfigurationError(
            "The Ollama model name is missing.\n\n"
            "Open the `.env` file inside the `env` folder and add: `OLLAMA_MODEL=llama3.2:1b` "
            "(or your chosen Ollama model). Save the file, then start the app again "
            "with: `streamlit run app.py`"
        )

    return model_name

def get_ollama_embed_model() -> str:
    """
    Returns the Ollama embedding model name loaded from env/.env.
    """
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "").strip()

    if embed_model == "":
        raise ConfigurationError(
            "The Ollama embedding model name is missing.\n\n"
            "Open `env/.env` and add: `OLLAMA_EMBED_MODEL=nomic-embed-text`"
        )

    return embed_model
