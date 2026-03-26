"""
orchestrator.py
───────────────
The brain of the pipeline. One Orchestrator instance per WebSocket connection.

Flow:
  Browser mic audio (binary)
    → ASR (Deepgram)   emits: transcript_interim, transcript_final
    → LLM (Groq)       emits: llm_start, llm_token, llm_end
    → TTS (ElevenLabs) emits: tts_start, [binary audio chunks], tts_end

All JSON events + binary audio go back to the same WebSocket.
"""

import asyncio
import json
import logging
import time
from typing import Callable

from pipeline.asr import ASRService
from pipeline.llm import LLMService
from pipeline.tts import TTSService, text_chunker
import config

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, send_text: Callable, send_bytes: Callable):
        """
        send_text(str)   — sends a JSON string over WebSocket
        send_bytes(bytes) — sends raw binary (audio) over WebSocket
        """
        self._send_text = send_text
        self._send_bytes = send_bytes

        self._asr = ASRService(config.DEEPGRAM_API_KEY)
        self._llm = LLMService(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL,
            base_url=config.GROQ_BASE_URL,
            system_prompt=config.SYSTEM_PROMPT,
        )
        self._tts = TTSService(
            api_key=config.ELEVENLABS_API_KEY,
            voice_id=config.ELEVENLABS_VOICE_ID,
        )

        self._pipeline_lock = asyncio.Lock()
        self._start_time: float = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self):
        self._asr.set_callbacks(
            on_interim=self._on_interim,
            on_final=self._on_final,
        )
        logger.info("Orchestrator: pipeline ready")

    async def stop(self):
        await self._asr.stop()
        logger.info("Orchestrator: pipeline stopped")

    # ── Inbound audio from browser ────────────────────────────────────────────

    async def handle_audio(self, chunk: bytes):
        """Called for every binary WebSocket frame from the browser."""
        await self._asr.send_audio(chunk)

    async def handle_message(self, data: str):
        """Called for every text/JSON WebSocket frame from the browser."""
        try:
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await self._send_text(json.dumps({"type": "pong"}))
            elif msg.get("type") == "clear_history":
                self._llm.clear_history()
                logger.info("Conversation history cleared")
        except Exception as e:
            logger.error(f"Message parse error: {e}")

    # ── ASR callbacks ─────────────────────────────────────────────────────────

    async def _on_interim(self, text: str):
        """Partial transcript — send to frontend for live display."""
        await self._send_text(json.dumps({
            "type": "transcript_interim",
            "text": text,
        }))

    async def _on_final(self, text: str):
        """
        Final transcript committed — kick off LLM → TTS.
        Uses a lock so overlapping speech doesn't start two pipelines.
        """
        self._start_time = time.time()
        logger.info(f"Final transcript: '{text}'")

        await self._send_text(json.dumps({
            "type": "transcript_final",
            "text": text,
        }))

        # Run the rest of the pipeline in the background
        asyncio.create_task(self._run_llm_tts(text))

    # ── LLM → TTS pipeline ────────────────────────────────────────────────────

    async def _run_llm_tts(self, user_text: str):
        async with self._pipeline_lock:
            try:
                await self._run_llm_tts_inner(user_text)
            except Exception as e:
                logger.error(f"Pipeline error: {e}")
                await self._send_text(json.dumps({
                    "type": "error",
                    "message": "Pipeline error — please try again.",
                }))

    async def _run_llm_tts_inner(self, user_text: str):
        # ── LLM ──────────────────────────────────────────────────────────────
        await self._send_text(json.dumps({"type": "llm_start"}))

        full_text = ""
        token_gen = self._llm.stream(user_text)

        # We need to both:
        #   1. Forward tokens to the frontend (for live text display)
        #   2. Buffer them into sentences for TTS
        # We do this by teeing the async generator via a queue.

        token_queue: asyncio.Queue = asyncio.Queue()

        async def forward_tokens():
            """Pull from LLM, push to frontend + queue for TTS."""
            nonlocal full_text
            try:
                async for token in token_gen:
                    full_text += token
                    await self._send_text(json.dumps({
                        "type": "llm_token",
                        "text": token,
                    }))
                    await token_queue.put(token)
            finally:
                await token_queue.put(None)   # sentinel

        async def queue_as_gen():
            """Wrap the queue as an async generator for text_chunker."""
            while True:
                item = await token_queue.get()
                if item is None:
                    return
                yield item

        # Start token forwarding in background
        llm_task = asyncio.create_task(forward_tokens())

        # ── TTS ───────────────────────────────────────────────────────────────
        await self._send_text(json.dumps({"type": "tts_start"}))
        tts_started = False

        try:
            async for sentence in text_chunker(queue_as_gen()):
                logger.debug(f"TTS chunk: '{sentence[:50]}'")
                async for audio_chunk in self._tts.stream(sentence):
                    await self._send_bytes(audio_chunk)
                    tts_started = True
        except asyncio.TimeoutError:
            logger.warning("TTS timeout")
        finally:
            await llm_task  # ensure LLM task is done

        await self._send_text(json.dumps({"type": "llm_end"}))
        await self._send_text(json.dumps({"type": "tts_end"}))

        elapsed = round((time.time() - self._start_time) * 1000)
        logger.info(f"Pipeline complete: {elapsed}ms | response: '{full_text[:60]}...'")