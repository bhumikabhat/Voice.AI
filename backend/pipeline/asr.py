import json
import asyncio
import logging
from typing import Callable, Optional
from deepgram import DeepgramClient, LiveTranscriptionEvents, LiveOptions

logger = logging.getLogger(__name__)


class ASRService:
    def __init__(self, api_key: str):
        self._client = DeepgramClient(api_key)
        self._connection = None
        self._on_interim: Optional[Callable] = None
        self._on_final: Optional[Callable] = None
        self._connected = False
        self._keepalive_task: Optional[asyncio.Task] = None

    def set_callbacks(self, on_interim, on_final):
        self._on_interim = on_interim
        self._on_final = on_final

    async def _ensure_connected(self):
        if self._connected and self._connection:
            return
        options = LiveOptions(
            model="nova-2",
            language="en-US",
            smart_format=True,
            interim_results=True,
            utterance_end_ms=1000,
            vad_events=True,
        )
        self._connection = self._client.listen.asynclive.v("1")
        self._connection.on(LiveTranscriptionEvents.Transcript, self._on_transcript)
        self._connection.on(LiveTranscriptionEvents.Error, self._on_error)
        await self._connection.start(options)
        self._connected = True
        logger.info("ASR: Deepgram connected")
        # Start keep-alive so Deepgram doesn't time out during silence
        self._keepalive_task = asyncio.create_task(self._keepalive())

    async def _keepalive(self):
        """Send a keep-alive every 8 seconds to prevent Deepgram timeout."""
        try:
            while self._connected and self._connection:
                await asyncio.sleep(8)
                if self._connected and self._connection:
                    await self._connection.send(json.dumps({"type": "KeepAlive"}))
        except Exception:
            pass

    async def send_audio(self, chunk: bytes):
        await self._ensure_connected()
        if self._connection:
            await self._connection.send(chunk)

    async def stop(self):
        self._connected = False
        if self._keepalive_task:
            self._keepalive_task.cancel()
            self._keepalive_task = None
        if self._connection:
            try:
                await self._connection.finish()
            except Exception:
                pass
            self._connection = None
        logger.info("ASR: stopped")

    async def _on_transcript(self, _client, result, **kwargs):
        try:
            alt = result.channel.alternatives[0]
            text = alt.transcript.strip()
            if not text:
                return
            if result.is_final:
                logger.info(f"ASR final: '{text}'")
                if self._on_final:
                    await self._on_final(text)
            else:
                if self._on_interim:
                    await self._on_interim(text)
        except Exception as e:
            logger.error(f"ASR transcript error: {e}")

    async def _on_error(self, _client, error, **kwargs):
        logger.error(f"ASR error: {error}")
        self._connected = False