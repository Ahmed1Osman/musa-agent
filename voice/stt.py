import os
import wave

# pyaudio install fix if it fails:
# Mac:     brew install portaudio && pip install pyaudio
# Ubuntu:  sudo apt install portaudio19-dev && pip install pyaudio
# Windows: pip install pipwin && pipwin install pyaudio

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False

from groq import Groq


def transcribe_audio(audio_file_path: str, language: str = "ar") -> str:
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        with open(audio_file_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=audio_file,
                language=language,
            )
        return transcription.text
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


def record_from_microphone(duration_seconds: int = 5) -> str:
    if not PYAUDIO_AVAILABLE:
        print("pyaudio is not installed. See comments at top of stt.py for install instructions.")
        return ""

    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    CHUNK = 1024
    output_path = "/tmp/musa_input.wav"

    audio = pyaudio.PyAudio()
    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)

    print("Recording... speak now")
    frames = []
    for _ in range(int(RATE / CHUNK * duration_seconds)):
        data = stream.read(CHUNK)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    audio.terminate()

    print("Processing...")
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))

    return transcribe_audio(output_path)
