"""
main.py
───────
FastAPI WebSocket server. One Orchestrator per connection.

Run with:
    uvicorn main:app --reload --port 8000
"""

import asyncio
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from pipeline.orchestrator import Orchestrator
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Assistant", version="1.0")

# Allow frontend served from any origin (local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    client = ws.client
    logger.info(f"Client connected: {client}")

    # Helpers passed to Orchestrator so it never touches ws directly
    async def send_text(data: str):
        try:
            await ws.send_text(data)
        except Exception:
            pass

    async def send_bytes(data: bytes):
        try:
            await ws.send_bytes(data)
        except Exception:
            pass

    orchestrator = Orchestrator(send_text=send_text, send_bytes=send_bytes)

    try:
        await orchestrator.start()

        while True:
            # receive_bytes handles BOTH binary and text frames
            msg = await ws.receive()

            if msg["type"] == "websocket.disconnect":
                break
            elif msg["type"] == "websocket.receive":
                data_bytes = msg.get("bytes") or None
                data_text  = msg.get("text")  or None

                if data_bytes:
                    print(f"[audio] {len(data_bytes)} bytes received")
                    await orchestrator.handle_audio(data_bytes)
                elif data_text:
                    await orchestrator.handle_message(data_text)

    except WebSocketDisconnect:
        logger.info(f"Client disconnected: {client}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await orchestrator.stop()
        logger.info(f"Orchestrator cleaned up for {client}")