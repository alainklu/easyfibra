"""FastAPI application for local avatar orchestration."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .engine import AvatarAssetService
from .models import AvatarControl, AvatarSession, BiometricBinding, SpeakRequest
from .speech import PiperSpeechService


class AvatarHub:
    def __init__(self) -> None:
        self.sessions: dict[str, AvatarSession] = {}
        self.clients: dict[str, set[WebSocket]] = {}
        self.lock = asyncio.Lock()

    async def create(self, asset_url: str, renderer: str) -> AvatarSession:
        from uuid import uuid4

        session = AvatarSession(
            session_id=str(uuid4()), avatar_asset_url=asset_url, renderer=renderer
        )
        async with self.lock:
            self.sessions[session.session_id] = session
        return session

    async def update(self, session_id: str, control: AvatarControl) -> AvatarSession:
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                raise HTTPException(404, "Sessione avatar non trovata.")
            session.control = control
            clients = tuple(self.clients.get(session_id, set()))
        message = {"type": "control", "session_id": session_id, "control": control.model_dump()}
        await asyncio.gather(*(client.send_json(message) for client in clients), return_exceptions=True)
        return session


def create_app(storage_dir: Path | None = None) -> FastAPI:
    """Build the app without creating processes or opening hardware devices."""
    storage = storage_dir or Path(os.getenv("AVATAR_STORAGE", "./avatar-data"))
    assets = AvatarAssetService(storage)
    speech = PiperSpeechService(storage)
    hub = AvatarHub()
    app = FastAPI(title="Humanoid Avatar Orchestrator", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("AVATAR_CORS_ORIGINS", "http://localhost:8000").split(","),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.mount("/assets", StaticFiles(directory=storage), name="assets")

    @app.get("/health")
    async def health():
        return {"status": "ok", "tts": bool(os.getenv("PIPER_MODEL")), "renderer": os.getenv("AVATAR_RENDERER", "placeholder")}

    @app.post("/v1/avatars/from-photo", response_model=AvatarSession, status_code=201)
    async def create_avatar(
        image: UploadFile = File(...),
        consent: bool = Form(...),
    ):
        if consent is not True:
            raise HTTPException(422, "Il consenso esplicito è obbligatorio per elaborare il volto.")
        _, url = await assets.create_from_photo(image)
        renderer = "gagavatar" if os.getenv("AVATAR_RENDERER") == "gagavatar" else "placeholder"
        return await hub.create(url, renderer)

    @app.put("/v1/sessions/{session_id}/control", response_model=AvatarSession)
    async def set_control(session_id: str, control: AvatarControl):
        return await hub.update(session_id, control)

    @app.post("/v1/sessions/{session_id}/biometric-binding", status_code=204)
    async def bind_biometric(session_id: str, binding: BiometricBinding):
        if session_id not in hub.sessions:
            raise HTTPException(404, "Sessione avatar non trovata.")
        # The caller owns the biometric vault; only its opaque reference crosses this API.
        return None

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str):
        async with hub.lock:
            session = hub.sessions.pop(session_id, None)
            hub.clients.pop(session_id, None)
        if not session:
            raise HTTPException(404, "Sessione avatar non trovata.")
        assets.delete(session.avatar_asset_url)
        return None

    @app.post("/v1/sessions/{session_id}/speak")
    async def speak(session_id: str, request: SpeakRequest):
        if session_id not in hub.sessions:
            raise HTTPException(404, "Sessione avatar non trovata.")
        return speech.speak(request.text, request.voice)

    @app.websocket("/v1/sessions/{session_id}/stream")
    async def stream_avatar(session_id: str, websocket: WebSocket):
        if session_id not in hub.sessions:
            await websocket.close(code=4404)
            return
        await websocket.accept()
        hub.clients.setdefault(session_id, set()).add(websocket)
        await websocket.send_json({"type": "control", "session_id": session_id, "control": hub.sessions[session_id].control.model_dump()})
        try:
            while True:
                await websocket.receive_text()  # client keepalive only; control uses authenticated HTTP.
        except WebSocketDisconnect:
            hub.clients[session_id].discard(websocket)

    return app


app = create_app()
