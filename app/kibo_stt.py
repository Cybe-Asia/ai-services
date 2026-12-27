"""Private multilingual lecture transcription process. No public AI routes or stored audio."""

from __future__ import annotations

import asyncio
import io
import math
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

MAX_BYTES = 24 * 1024 * 1024
MAX_SAMPLES = 600 * 16_000


def load_model():
    from faster_whisper import WhisperModel

    path = os.environ.get("KIBO_STT_MODEL_PATH")
    if not path or not Path(path).is_dir():
        raise RuntimeError("A local multilingual model directory is required")
    return WhisperModel(
        path, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
    )


@asynccontextmanager
async def lifespan(server: FastAPI):
    token = os.environ.get("KIBO_STT_TOKEN", "")
    if len(token) < 32:
        raise RuntimeError("Missing STT credentials")
    server.state.auth = ("Bearer " + token).encode()
    server.state.model = load_model()
    server.state.lock = asyncio.Lock()
    yield
    server.state.model = None


app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)


def decode(data: bytes):
    import av
    import numpy as np

    audio = np.empty(MAX_SAMPLES, dtype=np.float32)
    n = 0
    with av.open(io.BytesIO(data), mode="r", format="flac") as source:
        for frame in source.decode(audio=0):
            if (
                frame.sample_rate != 16_000
                or frame.layout.name != "mono"
                or frame.format.name != "s16"
                or n + frame.samples > MAX_SAMPLES
            ):
                raise ValueError("Invalid audio format")
            audio[n : n + frame.samples] = frame.to_ndarray().reshape(-1) / 32768.0
            n += frame.samples
    if not n:
        raise ValueError("Empty audio")
    return audio[:n]


def transcribe(model, data: bytes) -> list[dict]:
    audio = decode(data)
    segments, _ = model.transcribe(
        audio, beam_size=1, vad_filter=True, condition_on_previous_text=False
    )
    duration = len(audio) / 16_000
    output = []
    for segment in segments:
        text = segment.text.strip()
        start, end = float(segment.start), float(segment.end)
        if not text:
            continue
        if not (math.isfinite(end) and 0 <= start < end):
            raise ValueError("Invalid timestamp")
        # Whisper can extend the last segment into padding. Keep the part that
        # overlaps real samples and never create a replay link beyond this clip.
        if start >= duration:
            continue
        end = min(end, duration)
        if len(text) > 1000 or len(output) >= 1000:
            raise ValueError("Oversized transcript")
        output.append({"start": start, "end": end, "text": text})
    return output


async def read_audio(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Audio too large")
        data.extend(chunk)
    if not data.startswith(b"fLaC"):
        raise HTTPException(422, "Invalid format")
    return bytes(data)


@app.post("/internal/kibo/transcribe")
async def receive(request: Request) -> JSONResponse:
    state = request.app.state
    auth = request.headers.get("authorization", "").encode()
    if not secrets.compare_digest(auth, state.auth):
        raise HTTPException(401, "Invalid credentials")
    if request.headers.get("content-type") != "audio/flac":
        raise HTTPException(415, "Expected FLAC")
    if state.lock.locked():
        raise HTTPException(429, "Busy", headers={"Retry-After": "60"})
    async with state.lock:
        try:
            data = await asyncio.wait_for(read_audio(request), 20)
            result = await asyncio.to_thread(transcribe, state.model, data)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, "Transcription unavailable") from None
        response = JSONResponse({"segments": result}, headers={"Cache-Control": "no-store"})
        if len(response.body) > 256000:
            raise HTTPException(503, "Transcript too long")
        return response
