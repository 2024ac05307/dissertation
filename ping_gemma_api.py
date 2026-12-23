"""Send one minimal availability request to a configured Gemini API model."""

import argparse
from typing import Any

from google import genai

from verbalize_dataset import load_gemini_api_key

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def ping_model(client: Any, model_name: str | None = None) -> str:
    model_name = model_name or DEFAULT_MODEL
    response = client.models.generate_content(
        model=model_name,
        contents="Reply with exactly: GEMMA_API_OK",
        config={"temperature": 0},
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("The model returned an empty response.")
    return text.strip()


def error_status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
        if callable(status):
            status = status()
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model to ping (default: {DEFAULT_MODEL})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = load_gemini_api_key()
    if not api_key:
        print("Model API ping skipped: GEMINI_API_KEY is missing from .env and the environment.")
        return 2

    model_name = args.model
    try:
        ping_model(genai.Client(api_key=api_key), model_name)
    except Exception as error:
        status = error_status_code(error)
        status_text = f", HTTP {status}" if status is not None else ""
        print(f"Model API ping failed (model={model_name}, {type(error).__name__}{status_text}).")
        return 1

    print(f"Model API ping succeeded (model={model_name}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
