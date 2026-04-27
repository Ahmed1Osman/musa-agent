import os
import tempfile
from pathlib import Path
import httpx
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

_genai_client: genai.Client | None = None

# Models tried in order — skips 503/429 automatically
_VISION_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
]

_MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def _client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _genai_client


def _generate_with_fallback(contents: list) -> str:
    """Try vision models in order, skip on 503/429."""
    last_err = "No models available"
    for model in _VISION_MODELS:
        try:
            response = _client().models.generate_content(model=model, contents=contents)
            return response.text
        except Exception as e:
            err = str(e)
            if "503" in err or "429" in err or "UNAVAILABLE" in err or "quota" in err.lower():
                last_err = f"{model}: {err[:80]}"
                continue
            raise  # propagate unexpected errors immediately
    return f"Image analysis failed (all models unavailable): {last_err}"


def analyze_image(image_path: str, question: str = "Describe this image in detail", language: str = "ar") -> str:
    """Analyze a local image file using Gemini Vision."""
    try:
        image_data = Path(image_path).read_bytes()
        mime_type = _MIME_MAP.get(Path(image_path).suffix.lower(), "image/jpeg")
        lang_instruction = "Respond in Arabic." if language == "ar" else "Respond in English."
        return _generate_with_fallback([
            types.Part.from_bytes(data=image_data, mime_type=mime_type),
            f"{lang_instruction} {question}",
        ])
    except Exception as e:
        return f"Image analysis failed: {str(e)}"


def analyze_image_from_url(url: str, question: str = "Describe this image", language: str = "ar") -> str:
    """Download an image from URL and analyze it with Gemini Vision."""
    try:
        resp = httpx.get(url, timeout=15, follow_redirects=True, headers=_HEADERS)
        resp.raise_for_status()
        url_lower = url.lower()
        ext = ".png" if "png" in url_lower else ".gif" if "gif" in url_lower else ".webp" if "webp" in url_lower else ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        result = analyze_image(tmp_path, question=question, language=language)
        os.unlink(tmp_path)
        return result
    except Exception as e:
        return f"Could not fetch or analyze image from URL: {str(e)}"
