import logging
import os
import asyncio
import tempfile
from typing import AsyncGenerator

logger = logging.getLogger(__name__)


class TTSService:
    def __init__(self, api_key: str = "", voice_id: str = ""):
        self._ready = False

    async def stream(self, text: str) -> AsyncGenerator[bytes, None]:
        if not text.strip():
            return
        try:
            loop = asyncio.get_event_loop()
            audio_bytes = await loop.run_in_executor(None, self._synthesise, text)
            if audio_bytes:
                yield audio_bytes
        except Exception as e:
            logger.error(f"TTS error: {e}")

    def _synthesise(self, text: str) -> bytes:
        import pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        # Prefer Zira (female) on Windows
        for v in voices:
            if 'zira' in v.name.lower():
                engine.setProperty('voice', v.id)
                break
        engine.setProperty('rate', 170)
        engine.setProperty('volume', 1.0)
        tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp.close()
        try:
            engine.save_to_file(text, tmp.name)
            engine.runAndWait()
            with open(tmp.name, 'rb') as f:
                return f.read()
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
            engine.stop()


async def text_chunker(token_stream) -> AsyncGenerator[str, None]:
    SENTENCE_ENDS = {'.', '!', '?', '\n'}
    MAX_BUFFER = 120
    buffer = ""
    async for token in token_stream:
        buffer += token
        if any(buffer.rstrip().endswith(p) for p in SENTENCE_ENDS):
            chunk = buffer.strip()
            if chunk:
                yield chunk
            buffer = ""
        elif len(buffer) >= MAX_BUFFER:
            last_space = buffer.rfind(' ')
            if last_space > 0:
                yield buffer[:last_space].strip()
                buffer = buffer[last_space + 1:]
            else:
                yield buffer.strip()
                buffer = ""
    if buffer.strip():
        yield buffer.strip()