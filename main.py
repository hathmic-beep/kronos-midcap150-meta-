from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Set

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import KronOSEngine, REGIMES

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
BACKTEST_PATH = STATIC_DIR / "backtest_5y.json"
LIVE_STATE_PATH = STATIC_DIR / "live_state.json"

engine = KronOSEngine()
clients: Set[WebSocket] = set()


def require_control_token(x_kronos_token: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("KRONOS_API_TOKEN", "").strip()
    if expected and x_kronos_token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-KRONOS-TOKEN")


async def broadcast(payload: dict) -> None:
    if not clients:
        return
    msg = json.dumps(payload)
    dead: list[WebSocket] = []
    for ws in list(clients):
        try:
            await asyncio.wait_for(ws.send_text(msg), timeout=2.0)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def worker_loop() -> None:
    while True:
        try:
            engine.step()
            snap = engine.snapshot()
            engine.persist_snapshot(LIVE_STATE_PATH)
            await broadcast(snap)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[WARN] worker_loop error: {exc}")
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    task = asyncio.create_task(worker_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="KronOS Intraday Backend", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "running": engine.running,
        "killed": engine.killed,
        "regime": engine.regime,
        "universe_count": len(engine.universe),
        "ws_clients": len(clients),
    }


@app.get("/api/state")
async def get_state():
    return engine.snapshot()


@app.get("/api/backtest")
async def get_backtest():
    if not BACKTEST_PATH.exists():
        return JSONResponse(status_code=404, content={"detail": "backtest_5y.json not generated yet"})
    return JSONResponse(content=json.loads(BACKTEST_PATH.read_text(encoding="utf-8")))


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        await websocket.send_text(json.dumps(engine.snapshot()))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.discard(websocket)


class ConfigUpdate(BaseModel):
    starting_capital: float = Field(gt=0)
    risk_per_trade_pct: float = Field(ge=0.0, le=0.1)
    max_daily_loss_pct: float = Field(ge=0.0, le=0.5)
    meta_threshold: float = Field(ge=0.05, le=0.99)
    mode: str = Field(pattern="^(PAPER|LIVE)$")


@app.post("/api/config", dependencies=[Depends(require_control_token)])
async def update_config(body: ConfigUpdate):
    engine.cfg.starting_capital = body.starting_capital
    engine.cfg.risk_per_trade_pct = body.risk_per_trade_pct
    engine.cfg.max_daily_loss_pct = body.max_daily_loss_pct
    engine.cfg.meta_threshold = body.meta_threshold
    engine.cfg.mode = body.mode
    engine._record_nav()
    snap = engine.snapshot()
    engine.persist_snapshot(LIVE_STATE_PATH)
    await broadcast(snap)
    return {"ok": True, "config": snap["config"]}


@app.post("/api/regime", dependencies=[Depends(require_control_token)])
async def cycle_regime():
    idx = REGIMES.index(engine.regime)
    engine.regime = REGIMES[(idx + 1) % len(REGIMES)]
    snap = engine.snapshot()
    await broadcast(snap)
    return {"regime": engine.regime}


@app.post("/api/toggle", dependencies=[Depends(require_control_token)])
async def toggle_worker():
    if engine.killed:
        engine.killed = False
    engine.running = not engine.running
    snap = engine.snapshot()
    await broadcast(snap)
    return {"running": engine.running}


@app.post("/api/kill-switch", dependencies=[Depends(require_control_token)])
async def trigger_kill_switch():
    engine.kill_switch()
    snap = engine.snapshot()
    engine.persist_snapshot(LIVE_STATE_PATH)
    await broadcast(snap)
    return {"ok": True, "killed": True}


@app.post("/api/positions/{pos_id}/close", dependencies=[Depends(require_control_token)])
async def close_position(pos_id: int):
    closed = engine.close_position(pos_id)
    if not closed:
        raise HTTPException(status_code=404, detail="Position not found")
    snap = engine.snapshot()
    await broadcast(snap)
    return {"ok": True, "closed_id": pos_id}
