import io
import os
import sys
import tempfile
import threading
import time

import pyttsx3
from gtts import gTTS
from gtts.tts import gTTSError


def online_speech(text, lang="en", wait=4):
    result = []

    def run():
        try:
            buffer = io.BytesIO()
            gTTS(text=text, lang=lang, timeout=wait).write_to_fp(buffer)
            result.append(buffer.getvalue())
        except (gTTSError, OSError):
            pass

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(wait)
    return result[0] if result else None


def offline_speech(text, rate=150):
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        engine.save_to_file(text, path)
        engine.runAndWait()
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.remove(path)


def speak(text, offline=False):
    text = " ".join(text.split()).lower()
    if not text:
        return None, None
    if not offline:
        audio = online_speech(text)
        if audio:
            return audio, "audio/mp3"
    return offline_speech(text), "audio/wav"


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "hello my name is abbas"
    for offline in (False, True):
        start = time.time()
        audio, fmt = speak(text, offline=offline)
        path = os.path.join(tempfile.gettempdir(), f"tts_test.{fmt.split('/')[1]}")
        with open(path, "wb") as f:
            f.write(audio)
        print(f"{fmt}  {len(audio)} bytes  {time.time() - start:.2f}s  -> {path}")
