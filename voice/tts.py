import asyncio
import os
import edge_tts
from pydub import AudioSegment
from pydub.playback import play


def speak(text: str, voice: str = "ar-EG-SalmaNeural") -> None:
    try:
        output_path = "/tmp/musa_output.mp3"
        asyncio.run(edge_tts.Communicate(text, voice).save(output_path))
        audio = AudioSegment.from_mp3(output_path)
        play(audio)
    except Exception as e:
        print(f"TTS error: {e}")


def save_audio(text: str, output_path: str, voice: str = "ar-EG-SalmaNeural") -> str:
    try:
        asyncio.run(edge_tts.Communicate(text, voice).save(output_path))
        return output_path
    except Exception as e:
        print(f"TTS save error: {e}")
        return ""
