from dotenv import load_dotenv
load_dotenv()

import os
import time

# Enable LangSmith tracing only when a key is present
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "musa-agent"

from agent.graph import run_agent
from voice.tts import speak
from vision.image_analyzer import analyze_image_from_url
from vision.document_analyzer import analyze_document
from utils.logger import log_turn

print("=== Musa Agent ===")
user_name = input("What's your name? / ما اسمك؟ : ").strip()
if not user_name:
    user_name = "ahmed"
print(f"\nMarhaba {user_name}! Type your message or 'quit' to exit.\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        break

    # Shortcut: "image: URL" → direct image analysis
    if user_input.lower().startswith("image:"):
        url = user_input[6:].strip()
        print("Musa: analyzing image...")
        start = time.time()
        result = analyze_image_from_url(url, language="ar")
        elapsed = time.time() - start
        print(f"Musa: {result}\n")
        print(f"[{elapsed:.1f}s]\n")
        log_turn(user_id=user_name, user_input=user_input, response=result,
                 elapsed=elapsed, was_safe=True, provider="gemini")
        speak(result)
        continue

    # Shortcut: "doc: filepath" → direct document analysis
    if user_input.lower().startswith("doc:"):
        file_path = user_input[4:].strip()
        print("Musa: reading document...")
        start = time.time()
        result = analyze_document(file_path, language="ar")
        elapsed = time.time() - start
        summary = result["summary"]
        print(f"Musa: {summary}\n")
        print(f"[{elapsed:.1f}s]\n")
        log_turn(user_id=user_name, user_input=user_input, response=summary,
                 elapsed=elapsed, was_safe=True, provider="gemini")
        speak(summary)
        continue

    print("Musa: thinking...")
    start = time.time()
    response = run_agent(user_input, session_id=user_name, user_id=user_name)
    elapsed = time.time() - start

    print(f"Musa: {response}\n")
    print(f"[{elapsed:.1f}s]\n")

    log_turn(
        user_id=user_name,
        user_input=user_input,
        response=response,
        elapsed=elapsed,
        was_safe=True,
        provider="groq",
    )

    speak(response)

print("Session ended.")
