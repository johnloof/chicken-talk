"""FastAPI server for the Chicken Talk web app (see docs/web_api.md).

All audio happens on this machine; the browser is a control panel. By default
the server only listens on 127.0.0.1. There is no login, so only expose it to
other devices (--host 0.0.0.0) on a network you trust.
"""

from __future__ import annotations

import asyncio
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import fields
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..conversation import ConversationSettings
from ..live import Busy, EngineError, LiveEngine
from ..synthesize import ConfirmationRequired, RateLimited

STATIC_DIR = Path(__file__).parent / "static"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,80}\.wav$")
_SAFE_SESSION = re.compile(r"^[0-9]{8}-[0-9]{6}(-[0-9]+)?$")
STATUS_EVERY_S = 5.0


class SpeakRequest(BaseModel):
    phrase_id: str
    volume: float = 0.5
    seconds: float | None = None
    confirmed: bool = False
    target: str = Field("bird", pattern="^(bird|preview)$")


class ListenRequest(BaseModel):
    record: bool = True


class DevicesRequest(BaseModel):
    input_device: int | None = None
    output_device: int | None = None


class ConversationRequest(BaseModel):
    reply_to_clucks: bool = True
    reply_to_chicks: bool = True
    chick_pleasure_reply: str = "none"
    cackle_reply: str = "none"
    crow_reply: str = "none"
    volume: float = 0.4
    min_delay_s: float = 0.8
    max_delay_s: float = 2.0
    max_replies: int = 20
    max_minutes: float = 10.0
    record: bool = True
    open_with: str = "cluck"
    prompt_after_s: float = 60.0
    confirmed: bool = False


def _safe_file(base: Path, *parts: str) -> Path:
    path = base.joinpath(*parts).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise HTTPException(404, "Not found")
    return path


def create_app(engine: LiveEngine) -> FastAPI:
    clients: set[asyncio.Queue] = set()
    state: dict = {"loop": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["loop"] = asyncio.get_running_loop()

        async def ticker():  # plays_left recovers over time; keep clients current
            while True:
                await asyncio.sleep(STATUS_EVERY_S)
                if clients:
                    broadcast({"type": "status", **engine.status()})

        task = asyncio.create_task(ticker())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.to_thread(engine.stop_all)

    app = FastAPI(title="Chicken Talk", docs_url=None, redoc_url=None, lifespan=lifespan)

    def broadcast(msg: dict) -> None:  # called from engine threads
        loop = state["loop"]
        if loop is None:
            return
        for q in list(clients):
            loop.call_soon_threadsafe(q.put_nowait, msg)

    engine.subscribe(broadcast)

    # -- errors ------------------------------------------------------------------------

    @app.exception_handler(ConfirmationRequired)
    async def _confirm(_: Request, e: ConfirmationRequired):
        return JSONResponse({"detail": str(e), "needs_confirmation": True}, status_code=409)

    @app.exception_handler(RateLimited)
    async def _rate(_: Request, e: RateLimited):
        return JSONResponse({"detail": str(e), "retry_after": round(engine.limiter.retry_after(), 1)},
                            status_code=429)

    @app.exception_handler(Busy)
    async def _busy(_: Request, e: Busy):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(EngineError)
    async def _bad(_: Request, e: EngineError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def _missing(_: Request, e: FileNotFoundError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    # -- pages ---------------------------------------------------------------------------

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        page = STATIC_DIR / "index.html"
        if not page.exists():
            raise HTTPException(404, "Front end not built (chicken_talk/web/static/index.html missing)")
        return FileResponse(page)

    # -- API -----------------------------------------------------------------------------

    @app.get("/api/status")
    async def status():
        return engine.status()

    @app.get("/api/phrases")
    async def phrases():
        return await asyncio.to_thread(engine.phrase_list)

    @app.get("/api/devices")
    async def devices():
        try:
            import sounddevice as sd

            default_in, default_out = sd.default.device
            devs = list(sd.query_devices())
            ins = [{"index": i, "name": d["name"], "default": i == default_in}
                   for i, d in enumerate(devs) if d["max_input_channels"] > 0]
            outs = [{"index": i, "name": d["name"], "default": i == default_out}
                    for i, d in enumerate(devs) if d["max_output_channels"] > 0]
            return {"inputs": ins, "outputs": outs}
        except Exception as e:  # noqa: BLE001
            return {"inputs": [], "outputs": [], "error": str(e)}

    @app.post("/api/devices")
    async def set_devices(req: DevicesRequest):
        engine.set_devices(req.input_device, req.output_device)
        return engine.status()

    @app.post("/api/speak")
    async def speak(req: SpeakRequest):
        if req.target == "preview":
            return await asyncio.to_thread(engine.preview, req.phrase_id, req.seconds)
        said = await asyncio.to_thread(engine.speak, req.phrase_id, volume=req.volume, seconds=req.seconds,
                                       confirmed=req.confirmed)
        return {"ok": True, "said": said}

    @app.post("/api/listen/start")
    async def listen_start(req: ListenRequest):
        try:
            await asyncio.to_thread(engine.start_listening, req.record)
        except (OSError, RuntimeError) as e:  # no microphone, permission denied, ...
            raise HTTPException(400, f"Could not open the audio input: {e}") from None
        return engine.status()

    @app.post("/api/listen/stop")
    async def listen_stop():
        await asyncio.to_thread(engine.stop_listening)
        return engine.status()

    @app.get("/api/conversation/defaults")
    async def conversation_defaults():
        return ConversationSettings().to_dict()

    @app.post("/api/conversation/start")
    async def conversation_start(req: ConversationRequest):
        data = req.model_dump()
        confirmed = data.pop("confirmed")
        settings = ConversationSettings(**{f.name: data[f.name] for f in fields(ConversationSettings)})
        try:
            settings.validate()
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        await asyncio.to_thread(engine.start_conversation, settings, confirmed)
        return engine.status()

    @app.post("/api/conversation/stop")
    async def conversation_stop():
        await asyncio.to_thread(engine.stop_conversation)
        return engine.status()

    @app.post("/api/stop")
    async def stop_all():
        await asyncio.to_thread(engine.stop_all)
        return engine.status()

    # -- audio files ---------------------------------------------------------------------

    @app.get("/audio/preview/{name}")
    async def preview_audio(name: str):
        if not _SAFE_NAME.match(name):
            raise HTTPException(404, "Not found")
        return FileResponse(_safe_file(engine.web_dir / "preview", name), media_type="audio/wav")

    @app.get("/audio/said/{name}")
    async def said_audio(name: str):
        if not _SAFE_NAME.match(name):
            raise HTTPException(404, "Not found")
        return FileResponse(_safe_file(engine.web_dir / "said", name), media_type="audio/wav")

    @app.get("/audio/clips/{session}/clips/{name}")
    async def clip_audio(session: str, name: str):
        from ..teach import _root

        if not _SAFE_SESSION.match(session) or not _SAFE_NAME.match(name):
            raise HTTPException(404, "Not found")
        return FileResponse(_safe_file(_root(engine.teach_root) / "sessions", session, "clips", name),
                            media_type="audio/wav")

    # -- live events -----------------------------------------------------------------------

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        q: asyncio.Queue = asyncio.Queue()
        clients.add(q)
        try:
            await socket.send_json({"type": "status", **engine.status()})
            for msg in list(engine.history):
                await socket.send_json(msg)
            while True:
                await socket.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.discard(q)

    return app


def run(host: str = "127.0.0.1", port: int = 8765, demo_file: Path | None = None,
        audio_out: bool = True, open_browser: bool = False) -> None:
    import socket

    import uvicorn

    from ..live import DemoFileSource

    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as probe:
        try:
            probe.bind((host, port))
        except OSError:
            raise SystemExit(f"Port {port} is already in use by another program, so the browser would reach "
                             f"that program instead of Chicken Talk. Pick another port, e.g. --port {port + 5}.")

    kwargs = {}
    if demo_file:
        kwargs["source_factory"] = lambda sr, dev: DemoFileSource(demo_file, sr)
        kwargs["source_name"] = f"demo: {Path(demo_file).name}"
    engine = LiveEngine(audio_out=audio_out, **kwargs)
    if host not in ("127.0.0.1", "localhost", "::1"):
        engine.host_warning = (f"This app is reachable from other devices ({host}) with no login. "
                               "Only do this on a network you trust.")
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    print(f"Chicken Talk web app: {url}  (Ctrl-C to stop)")
    if engine.host_warning:
        print("WARNING:", engine.host_warning)
    if open_browser:
        threading.Timer(1.0, lambda: __import__("webbrowser").open(url)).start()
    uvicorn.run(create_app(engine), host=host, port=port, log_level="warning")
