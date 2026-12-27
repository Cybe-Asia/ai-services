from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import kibo_stt


class Model:
    def transcribe(self, audio, **kwargs):
        assert kwargs["vad_filter"]
        return [SimpleNamespace(start=0.25, end=1.2, text=" Fotosintesis. ")], None


def test_transcription_is_private_and_bounded(monkeypatch):
    token = "t" * 32
    monkeypatch.setenv("KIBO_STT_TOKEN", token)
    monkeypatch.setattr(kibo_stt, "load_model", Model)
    monkeypatch.setattr(kibo_stt, "decode", lambda _: range(32000))
    headers = {"Authorization": "Bearer " + token, "Content-Type": "audio/flac"}
    path = "/internal/kibo/transcribe"
    with TestClient(kibo_stt.app) as client:
        assert client.post(path, content=b"fLaC").status_code == 401
        assert client.post(path, headers=headers, content=b"RIFF").status_code == 422
        reply = client.post(path, headers=headers, content=b"fLaC")
        assert reply.json() == {"segments": [{"start": 0.25, "end": 1.2, "text": "Fotosintesis."}]}
        assert reply.headers["cache-control"] == "no-store"
        monkeypatch.setattr(kibo_stt, "MAX_BYTES", 5)
        assert client.post(path, headers=headers, content=b"fLaC123").status_code == 413
        monkeypatch.setattr(kibo_stt, "decode", lambda _: range(100))
        assert kibo_stt.transcribe(Model(), b"fLaC") == []


def test_whisper_tail_is_clipped_to_decoded_audio(monkeypatch):
    # A 35.46 s recording produced a final Whisper segment ending at 37 s.
    samples = 567310
    monkeypatch.setattr(kibo_stt, "decode", lambda _: range(samples))
    segments = [
        SimpleNamespace(start=0.0, end=30.0, text="First"),
        SimpleNamespace(start=30.0, end=37.0, text=" Last "),
        SimpleNamespace(start=37.0, end=39.0, text="Outside the clip"),
    ]
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: (segments, None))
    assert kibo_stt.transcribe(model, b"fLaC") == [
        {"start": 0.0, "end": 30.0, "text": "First"},
        {"start": 30.0, "end": samples / 16000, "text": "Last"},
    ]


@pytest.mark.parametrize(
    ("start", "end"), [(0, float("nan")), (1, float("inf")), (1, 0), (-1, 1)]
)
def test_bad_timestamp_is_still_rejected(monkeypatch, start, end):
    monkeypatch.setattr(kibo_stt, "decode", lambda _: range(32000))
    segments = [SimpleNamespace(start=start, end=end, text="Invalid")]
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: (segments, None))
    with pytest.raises(ValueError, match="Invalid timestamp"):
        kibo_stt.transcribe(model, b"fLaC")
