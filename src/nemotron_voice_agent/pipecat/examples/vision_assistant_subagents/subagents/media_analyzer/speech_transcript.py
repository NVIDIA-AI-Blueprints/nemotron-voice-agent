# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speech transcripts of uploaded audio and video using Nemotron streaming ASR."""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
import threading
from pathlib import Path

import imageio_ffmpeg
import riva.client
from loguru import logger

_FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_SAMPLE_RATE = 16000
_CHUNK_BYTES = _SAMPLE_RATE * 2 // 10
_DECODE_TIMEOUT_SECONDS = 60
_RECOGNIZE_TIMEOUT_SECONDS = 45.0


def decode_pcm(media: bytes, *, sample_rate: int = _SAMPLE_RATE) -> bytes:
    """Decode the first audio track of ``media`` to 16-bit mono PCM, or ``b""`` when absent."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "media"
        source.write_bytes(media)
        result = subprocess.run(
            [_FFMPEG, "-nostdin", "-i", str(source), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"],
            capture_output=True,
            timeout=_DECODE_TIMEOUT_SECONDS,
            check=False,
        )
    if result.returncode != 0:
        logger.info(f"Upload has no decodable audio track: {result.stderr.decode(errors='replace')[-200:]!r}")
        return b""
    return result.stdout


class SpeechTranscriber:
    """Transcribes uploaded audio or video tracks with the session's Nemotron ASR service."""

    def __init__(
        self,
        *,
        server: str,
        use_ssl: bool,
        api_key: str = "",
        function_id: str = "",
        model: str = "",
        language_code: str = "en-US",
    ) -> None:
        """Configure the gRPC endpoint shared with live ASR."""
        self._server = server
        self._use_ssl = use_ssl
        self._api_key = api_key
        self._function_id = function_id
        self._model = model
        self._language_code = language_code or "en-US"

    async def transcribe(self, media: bytes) -> str:
        """Return the speech transcript of ``media``'s audio track, or ``""`` when silent."""
        pcm = await asyncio.to_thread(decode_pcm, media)
        if not pcm:
            return ""
        return await asyncio.to_thread(self._recognize, pcm)

    def _recognize(self, pcm: bytes) -> str:
        metadata = []
        if self._function_id:
            metadata.append(["function-id", self._function_id])
        if self._api_key:
            metadata.append(["authorization", f"Bearer {self._api_key}"])
        auth = riva.client.Auth(None, self._use_ssl, self._server, metadata)
        timed_out = threading.Event()

        def _abort_stalled_channel() -> None:
            timed_out.set()
            channel = getattr(auth, "channel", None)
            if channel is not None:
                channel.close()

        timer = threading.Timer(_RECOGNIZE_TIMEOUT_SECONDS, _abort_stalled_channel)
        timer.daemon = True
        timer.start()
        try:
            service = riva.client.ASRService(auth)
            config = riva.client.StreamingRecognitionConfig(
                config=riva.client.RecognitionConfig(
                    encoding=riva.client.AudioEncoding.LINEAR_PCM,
                    language_code=self._language_code,
                    model=self._model,
                    max_alternatives=1,
                    enable_automatic_punctuation=True,
                    sample_rate_hertz=_SAMPLE_RATE,
                    audio_channel_count=1,
                ),
                interim_results=False,
            )
            chunks = (pcm[start : start + _CHUNK_BYTES] for start in range(0, len(pcm), _CHUNK_BYTES))
            finals: list[str] = []
            for response in service.streaming_response_generator(audio_chunks=chunks, streaming_config=config):
                for result in response.results:
                    if result.is_final and result.alternatives:
                        finals.append(result.alternatives[0].transcript.strip())
        except Exception:
            if timed_out.is_set():
                raise TimeoutError(
                    f"Upload speech recognition timed out after {_RECOGNIZE_TIMEOUT_SECONDS:.0f}s"
                ) from None
            raise
        finally:
            timer.cancel()
            channel = getattr(auth, "channel", None)
            if channel is not None:
                channel.close()
        if timed_out.is_set():
            raise TimeoutError(f"Upload speech recognition timed out after {_RECOGNIZE_TIMEOUT_SECONDS:.0f}s")
        transcript = " ".join(text for text in finals if text)
        logger.info(f"Upload speech transcript: pcm_bytes={len(pcm)}, transcript_chars={len(transcript)}")
        return transcript
