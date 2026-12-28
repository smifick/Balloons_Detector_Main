from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Engine
from .laser_serial import LaserSerial
from .schemas import AimInput, CameraInput, ClientInput, ConnectionInput, JogInput, LaserConnectionInput, MotorInput, SettingsInput, TargetInput

STATIC = Path(__file__).parent / "static"


def create_app(engine=None, autostart_camera=True):
    engine = engine or Engine()
    token = secrets.token_urlsafe(32)
    laser = LaserSerial()
    ports_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        engine.start()
        if autostart_camera:
            engine.start_camera(0)
        try:
            yield
        finally:
            try:
                laser.release()
            finally:
                engine.close()

    app = FastAPI(title="Balloon Control · SimpleBGC", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine = engine
    app.state.control_token = token
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_control(request: Request, call_next):
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Разрешено только локальное окно панели"}, status_code=403)
        if request.method == "POST":
            if not hmac.compare_digest(request.headers.get("x-control-token", ""), token):
                return JSONResponse({"detail": "Обновите страницу панели"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8").replace("__CONTROL_TOKEN__", token)

    @app.get("/api/state")
    def state():
        return engine.snapshot()

    @app.post("/api/laser/prepare")
    def laser_prepare(body: LaserConnectionInput):
        from serial.tools import list_ports
        with ports_lock:
            if engine.board_info and engine.board_info.get("port") == body.port:
                raise ValueError("Выберите отдельный порт для NodeMCU")
            if body.port not in {port.device for port in list_ports.comports() if port.vid}:
                raise ValueError("Выберите доступный USB COM-порт")
            try:
                laser.prepare(body.port)
            except (OSError, RuntimeError) as error:
                raise HTTPException(409, str(error)) from error
        return {"ok": True}

    @app.post("/api/laser/{operation}")
    def laser_control(operation: str, body: ClientInput):
        try:
            if operation == "release":
                laser.release(body.client)
            elif operation in ("hold", "renew"):
                laser.hold(body.client, renew=operation == "renew")
            else:
                raise HTTPException(404)
        except (OSError, RuntimeError) as error:
            raise HTTPException(409, str(error)) from error
        return {"ok": True}

    @app.get("/api/ports")
    def ports():
        from serial.tools import list_ports
        found = [{"port": port.device, "description": port.description,
                  "usb": bool(port.vid), "preferred": port.vid == 0x10C4 and port.pid == 0xEA60}
                 for port in list_ports.comports()]
        return sorted(found, key=lambda port: (not port["preferred"], not port["usb"], port["port"]))

    @app.get("/api/events")
    async def events(request: Request, client: str = ""):
        async def stream():
            try:
                while not await request.is_disconnected():
                    snapshot = engine.snapshot(with_frame=True)
                    yield "data: " + json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n\n"
                    await asyncio.sleep(1 / 30)
            finally:
                with engine.lock:
                    if client and engine.owner == client:
                        engine.stop("Окно управления отключено")
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.post("/api/connect")
    def connect(body: ConnectionInput):
        with ports_lock:
            if not body.simulated:
                from serial.tools import list_ports
                if body.port not in {port.device for port in list_ports.comports()}:
                    raise ValueError("Выберите доступный COM-порт")
                laser_port = laser.port
                if laser_port and laser_port.port == body.port:
                    raise ValueError("Этот COM-порт занят NodeMCU")
            try:
                engine.connect(**body.model_dump())
            except (OSError, TimeoutError, RuntimeError) as error:
                raise HTTPException(409, str(error))
        return engine.snapshot()

    @app.post("/api/disconnect")
    def disconnect():
        engine.disconnect()
        return engine.snapshot()

    @app.post("/api/motors")
    def motors(body: MotorInput):
        try:
            engine.set_motors(body.enabled)
        except (OSError, TimeoutError, RuntimeError) as error:
            engine.stop("Не удалось переключить моторы")
            raise HTTPException(409, str(error))
        return engine.snapshot()

    @app.post("/api/target")
    def target(body: TargetInput):
        engine.select(body.track_id)
        return engine.snapshot()

    @app.post("/api/start")
    def start(body: ClientInput):
        try:
            engine.arm(body.client)
        except (OSError, TimeoutError, RuntimeError) as error:
            engine.stop("Не удалось начать наведение")
            raise HTTPException(409, str(error))
        return engine.snapshot()

    @app.post("/api/stop")
    def stop():
        engine.stop()
        return engine.snapshot()

    @app.post("/api/heartbeat")
    def heartbeat(body: ClientInput):
        engine.heartbeat(body.client)
        return {"ok": True}

    @app.post("/api/jog")
    def jog(body: JogInput):
        received = time.perf_counter()
        if body.renew:
            return {"active": engine.renew_jog(body.client)}
        if not (body.pitch or body.yaw):
            engine.release_jog(body.client)
            return {"ok": True}
        if abs(body.pitch) + abs(body.yaw) != 1:
            raise ValueError("Выберите одно направление")
        try:
            written, timing = None, None
            measurement = engine.jog(body.pitch, body.yaw, body.client)
        except (OSError, TimeoutError, RuntimeError) as error:
            engine.stop("Проверка направления остановлена")
            raise HTTPException(409, str(error))
        if body.measure:
            measurement[0].wait(timeout=0.4)
            written = measurement[1]
            if written is not None:
                timing = round((written - received) * 1000, 1)
            return {"serial_write_ms": timing}
        return engine.snapshot()

    @app.post("/api/home")
    def home():
        engine.set_home()
        return engine.snapshot()

    @app.post("/api/settings")
    def settings(body: SettingsInput):
        engine.apply_settings(body.model_dump())
        return engine.snapshot()

    @app.post("/api/calibration")
    def calibration(body: AimInput):
        engine.calibrate_aim(**body.model_dump())
        return engine.snapshot()

    @app.post("/api/camera/start")
    def camera_start(body: CameraInput):
        engine.start_camera(body.source)
        return engine.snapshot()

    @app.post("/api/camera/stop")
    def camera_stop():
        engine.stop_camera()
        return engine.snapshot()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
