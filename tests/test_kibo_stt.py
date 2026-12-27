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
        with pytest.raises(ValueError):
            kibo_stt.transcribe(Model(), b"fLaC")
