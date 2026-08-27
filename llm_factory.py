import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Load environment variables from .env file
load_dotenv()

# Load model configuration from config.json
with open("config.json", "r") as f:
    config = json.load(f)

def get_llm():
    """
    Factory function to instantiate and return the configured LLM instance
    based on provider settings in config.json.
    """
    provider = config.get("provider", "").lower()

    if provider == "openai":
        cfg = config["openai"]
        print(f"Using OpenAI model: {cfg['model']}")
        max_tokens = cfg.get("max_tokens") or cfg.get("max_output_tokens", 200)
        return ChatOpenAI(
            model=cfg["model"],
            temperature=cfg.get("temperature", 0.7),
            max_tokens=max_tokens,
            api_key=os.getenv("OPENAI_API_KEY")
        )

    elif provider == "gemini":
        cfg = config["gemini"]
        print(f"Using Gemini model: {cfg['model']}")
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        max_tokens = cfg.get("max_output_tokens") or cfg.get("max_tokens", 200)
        return ChatGoogleGenerativeAI(
            model=cfg["model"],
            temperature=cfg.get("temperature", 0.7),
            max_output_tokens=max_tokens,
            google_api_key=api_key
        )

    else:
        print(f"Error: Unsupported provider '{provider}' in config.json")
        return None
