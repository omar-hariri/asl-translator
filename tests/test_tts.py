import time

from gtts.tts import gTTSError

from app import tts


def test_empty_text():
    assert tts.speak("") == (None, None)
    assert tts.speak("   ") == (None, None)


def test_online(monkeypatch):
    sent = []
    monkeypatch.setattr(tts, "online_speech", lambda text: sent.append(text) or b"mp3")
    assert tts.speak("  HELLO   WORLD ") == (b"mp3", "audio/mp3")
    assert sent == ["hello world"]


def test_offline():
    audio, fmt = tts.speak("hello", offline=True)
    assert fmt == "audio/wav"
    assert audio[:4] == b"RIFF"
    assert len(audio) > 1000


def test_falls_back_when_no_internet(monkeypatch):
    monkeypatch.setattr(tts, "online_speech", lambda text: None)
    audio, fmt = tts.speak("hello")
    assert fmt == "audio/wav"
    assert audio[:4] == b"RIFF"


def test_online_gives_up_on_errors(monkeypatch):
    class BrokenGTTS:
        def __init__(self, **kwargs):
            pass

        def write_to_fp(self, fp):
            raise gTTSError("Failed to connect")

    monkeypatch.setattr(tts, "gTTS", BrokenGTTS)
    assert tts.online_speech("hello") is None


def test_online_gives_up_when_slow(monkeypatch):
    class SlowGTTS:
        def __init__(self, **kwargs):
            pass

        def write_to_fp(self, fp):
            time.sleep(3)
            fp.write(b"late")

    monkeypatch.setattr(tts, "gTTS", SlowGTTS)
    start = time.time()
    assert tts.online_speech("hello", wait=0.5) is None
    assert time.time() - start < 1.5
