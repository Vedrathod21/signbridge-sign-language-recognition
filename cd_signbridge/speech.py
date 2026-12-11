"""Speech output abstraction. NullSpeech records utterances (used in tests/demo);
Pyttsx3Speech is an optional offline backend (not exercised in this build)."""
class NullSpeech:
    def __init__(self):
        self.spoken = []

    def say(self, text: str):
        if text:
            self.spoken.append(text)


class Pyttsx3Speech:  # pragma: no cover - requires pyttsx3 + audio device
    def __init__(self):
        import pyttsx3
        self._e = pyttsx3.init()

    def say(self, text: str):
        self._e.say(text); self._e.runAndWait()
