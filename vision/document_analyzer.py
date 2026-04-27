import os
from pathlib import Path
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Module-level singleton — avoids "client has been closed" errors
_genai_client: genai.Client | None = None

_TEXT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
]


def _client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _genai_client


def _generate_with_fallback(prompt: str) -> str:
    """Try text models in order, skip on 503/429."""
    last_err = "No models available"
    for model in _TEXT_MODELS:
        try:
            return _client().models.generate_content(model=model, contents=prompt).text
        except Exception as e:
            err = str(e)
            if "503" in err or "429" in err or "UNAVAILABLE" in err or "quota" in err.lower():
                last_err = f"{model}: {err[:80]}"
                continue
            raise
    return f"Document analysis failed (all models unavailable): {last_err}"


def extract_text_from_file(file_path: str) -> str:
    """Extract raw text from .txt, .md, or .pdf files."""
    path = Path(file_path)
    if path.suffix.lower() in [".txt", ".md"]:
        return path.read_text(encoding="utf-8")
    elif path.suffix.lower() == ".pdf":
        try:
            import PyPDF2
            text = ""
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except ImportError:
            return "PyPDF2 not installed. Run: pip install PyPDF2"
        except Exception as e:
            return f"PDF extraction failed: {str(e)}"
    else:
        return f"Unsupported file type: {path.suffix}"


def analyze_document(file_path: str, question: str = "Summarize this document", language: str = "ar") -> dict:
    """Analyze a document and return a structured result dict."""
    try:
        content = extract_text_from_file(file_path)
        if not content or content.startswith(("Unsupported", "PDF extraction failed", "PyPDF2")):
            return {"summary": content, "key_points": [], "document_type": "unknown", "language": language}

        if len(content) > 10000:
            content = content[:10000] + "\n...[document truncated at 10,000 chars]"

        lang_instruction = "Respond in Arabic." if language == "ar" else "Respond in English."
        prompt = f"""{lang_instruction}

Analyze this document and answer: {question}

Then provide:
1. A 2-3 sentence summary
2. 3-5 key points as a bullet list
3. Document type (report, article, code, contract, etc.)

Document content:
{content}"""

        raw = _generate_with_fallback(prompt)
        lines = [l.strip() for l in raw.split("\n") if l.strip()]
        key_points = [
            l.lstrip("•-*123456789. ")
            for l in lines
            if l.startswith(("•", "-", "*", "1", "2", "3", "4", "5"))
        ]
        return {"summary": raw, "key_points": key_points[:5], "document_type": "document", "language": language}
    except Exception as e:
        return {"summary": f"Document analysis failed: {str(e)}", "key_points": [], "document_type": "unknown", "language": language}
