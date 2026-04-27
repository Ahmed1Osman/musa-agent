import asyncio
import concurrent.futures
import os
import edge_tts
from pydub import AudioSegment
from pydub.playback import play


async def _tts_save(text: str, voice: str, path: str) -> None:
    await edge_tts.Communicate(text, voice).save(path)


def _run_tts(text: str, voice: str, path: str) -> None:
    """Run TTS safely whether or not an event loop is already running."""
    try:
        loop = asyncio.get_running_loop()
        # Inside an existing loop (FastAPI/uvicorn) — run in a fresh thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, _tts_save(text, voice, path)).result(timeout=30)
    except RuntimeError:
        # No running loop (CLI / main.py) — run directly
        asyncio.run(_tts_save(text, voice, path))


def speak(text: str, voice: str = "ar-EG-SalmaNeural") -> None:
    try:
        output_path = "/tmp/musa_output.mp3"
        _run_tts(text, voice, output_path)
        audio = AudioSegment.from_mp3(output_path)
        play(audio)
    except Exception as e:
        print(f"TTS error: {e}")


def save_audio(text: str, output_path: str, voice: str = "ar-EG-SalmaNeural") -> str:
    try:
        _run_tts(text, voice, output_path)
        return output_path
    except Exception as e:
        print(f"TTS save error: {e}")
        return ""
