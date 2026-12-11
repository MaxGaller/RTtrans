"""RTtrans 推理服务器（M1）: FastAPI + WebSocket 流式管道。

端点:
- GET /healthz          健康检查（模型就绪、会话统计）
- WS  /stream           字幕流（hello 鉴权 → 二进制 PCM 帧 → 字幕事件）

连接策略（§3.2）: 同一时刻至多 1 路活跃音频（active），其余连接为只读镜像
（passive，收同样的事件）；active 断开时按 hello 顺序补位。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .asr import ASREngine
from .audio import FrameParseError, FrameReassembler
from .config import ServerConfig, load_config
from .pipeline import Pipeline
from .protocol import HelloAck, HelloMsg, ErrorEvent
from .translate import MTTranslate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rttrans")

ROOT = Path(__file__).resolve().parents[2]  # server/
MODELS_DIR = ROOT / "models"


class AppState:
    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self.asr: ASREngine | None = None
        self.mt: MTTranslate | None = None
        self.active_ws: WebSocket | None = None
        self.active_pipeline: Pipeline | None = None
        self.passives: set[WebSocket] = set()
        self.sessions_total = 0


state: AppState | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global state
    cfg, token_generated = load_config(ROOT / "server_config.json")
    log.info(
        "config loaded (host=%s:%d, token %s)",
        cfg.host, cfg.port,
        "auto-generated" if token_generated else "from config",
    )
    st = AppState(cfg)
    state = st

    asr_path = Path(cfg.asr.model_path)
    st.asr = ASREngine(asr_path if asr_path.is_absolute() else ROOT / asr_path, cfg.asr)
    st.mt = MTTranslate(cfg.llm, ROOT)

    async def _load_with_retry(name: str, coro_fn, attempts: int = 3):
        """模型加载失败重试（文件 IO/端口抖动等瞬时错误），指数退避。"""
        for i in range(attempts):
            try:
                await coro_fn()
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                log.error("%s startup failed (attempt %d/%d): %s", name, i + 1, attempts, e)
                if i < attempts - 1:
                    await asyncio.sleep(2 * (i + 1))
        log.error("%s startup: giving up after %d attempts", name, attempts)

    # 模型后台加载，服务先监听（healthz 报 loading）
    asr_task = asyncio.create_task(
        _load_with_retry("ASR", st.asr.start), name="load-asr"
    )
    mt_task = asyncio.create_task(
        _load_with_retry("MT", st.mt.start), name="load-mt"
    )

    yield

    for t in (asr_task, mt_task):
        t.cancel()
    if st.active_pipeline:
        await st.active_pipeline.close()
    await st.mt.stop()
    await st.asr.stop()


app = FastAPI(title="RTtrans server", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    assert state is not None
    asr_ready = bool(state.asr and state.asr.ready.is_set())
    mt_ready = bool(state.mt and state.mt.ready.is_set())
    return {
        "status": "ok" if (asr_ready and mt_ready) else "loading",
        "asr_ready": asr_ready,
        "mt": state.mt.info() if state.mt else None,
        "asr_model": state.cfg.asr.model_path,
        "active": state.active_ws is not None,
        "passives": len(state.passives),
        "pipeline": state.active_pipeline.stats() if state.active_pipeline else None,
        "sessions_total": state.sessions_total,
    }


# ---------------------------------------------------------------------- websocket


async def _recv_hello(ws: WebSocket) -> HelloMsg:
    raw = await asyncio.wait_for(ws.receive_text(), timeout=10)
    msg = HelloMsg(**json.loads(raw))
    if msg.type != "hello":
        raise ValueError("first message must be hello")
    return msg


def _check_token(msg: HelloMsg) -> bool:
    cfg = state.cfg
    if not cfg.token:  # 免鉴权模式
        return True
    return msg.token == cfg.token


async def _send(ws: WebSocket, obj: dict) -> None:
    await ws.send_text(json.dumps(obj, ensure_ascii=False))


# 下行发送超时: 客户端停止读取（死进程/挂死窗口）时 send_text 背压会永久阻塞，
# 进而卡死翻译 worker 与音频路径。超时即视为会话僵死，抛出由上层断开回收。
SEND_TIMEOUT_SEC = 2.0


class SlowConsumerError(Exception):
    """下行发送超时——客户端停止消费事件。"""


async def _emit_to(st: AppState, active_ws: WebSocket, ev: dict) -> None:
    """下行事件: 发给活跃连接，并镜像给所有 passive。

    active 发送带超时兜底；超时抛 SlowConsumerError，
    由 _run_active 的调用方断开连接、回收 pipeline（worker 解卡）。
    """
    text = json.dumps(ev, ensure_ascii=False)
    try:
        await asyncio.wait_for(active_ws.send_text(text), timeout=SEND_TIMEOUT_SEC)
    except asyncio.TimeoutError as e:
        raise SlowConsumerError(
            f"client stopped consuming events (send>{SEND_TIMEOUT_SEC}s)"
        ) from e
    for p in list(st.passives):
        try:
            await asyncio.wait_for(p.send_text(text), timeout=SEND_TIMEOUT_SEC)
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            st.passives.discard(p)  # 镜像失败不影响主链路


async def _run_active(ws: WebSocket, hello: HelloMsg) -> None:
    """活跃连接: 音频入口 + 管道宿主。"""
    st = state
    pipeline = Pipeline(
        cfg=st.cfg,
        asr=st.asr,
        mt=st.mt,
        session=hello.session,
        emit=lambda ev: _emit_to(st, ws, ev),
        vad_model_path=MODELS_DIR / "silero_vad.onnx",
    )
    st.active_pipeline = pipeline
    st.active_ws = ws
    st.sessions_total += 1
    reasm = FrameReassembler(st.cfg.sample_rate)

    await _send(
        ws,
        HelloAck(
            sample_rate=st.cfg.sample_rate,
            asr_model=Path(st.cfg.asr.model_path).name,
            mt_model=st.mt._model_name,
            mt_profile=pipeline.profile,
        ).model_dump(),
    )
    await pipeline.start()

    async def _partial_loop():
        """partial 周期下发: 读 MLX 流式 stable_text，有更新才发（免重画抖动）。"""
        while True:
            await asyncio.sleep(0.25)
            ev = await pipeline.pump_partial()
            if ev is not None:
                await _emit_to(st, ws, ev)

    partial_task = asyncio.create_task(_partial_loop())

    slow_consumer: SlowConsumerError | None = None
    try:
        while True:
            msg = await ws.receive()  # text=control, bytes=音频
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            text = msg.get("text")
            if text is not None:
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "control":
                    await _handle_control(st, ws, pipeline, obj)
                continue
            if data is None:
                continue
            try:
                pcm = reasm.push(data)
            except FrameParseError as e:
                if str(e) == "dup":
                    continue
                await _send(ws, ErrorEvent(code="bad_frame", msg=str(e)).model_dump())
                continue
            if not st.asr.ready.is_set():
                await _send(ws, ErrorEvent(code="not_ready", msg="ASR loading").model_dump())
                continue
            events = await pipeline.feed_audio(pcm)
            for ev in events:
                t = ev.get("type", "")
                if t == "_internal_vad_open":
                    await _emit_to(st, ws, {"type": "status", "state": "speaking"})
                elif t == "_internal_vad_close":
                    await _emit_to(st, ws, {"type": "status", "state": "listening"})
                elif not t.startswith("_internal"):
                    await _emit_to(st, ws, ev)
    except SlowConsumerError as e:
        # 客户端停止消费（挂死/半开连接）: 记录并主动断开，
        # 让 pipeline 回收、翻译 worker 解卡（队列随 close 清理）
        slow_consumer = e
        log.warning("slow consumer detected: %s — disconnecting", e)
    finally:
        partial_task.cancel()
        # 慢消费者: 跳过 flush 尾段下发（发不出去），直接回收
        if slow_consumer is None:
            # 会话结束: 冲刷悬挂段（VAD 未关段的尾部语音也要出 final）
            try:
                tail_events = await asyncio.wait_for(pipeline.flush(), timeout=15)
                for ev in tail_events:
                    if ev.get("type") == "_internal_vad_open":
                        await _emit_to(st, ws, {"type": "status", "state": "speaking"})
                    elif ev.get("type") == "_internal_vad_close":
                        await _emit_to(st, ws, {"type": "status", "state": "listening"})
                    else:
                        await _emit_to(st, ws, ev)
            except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
                log.warning("final flush failed: %s", e)
        if st.active_pipeline is pipeline:
            st.active_pipeline = None
        if st.active_ws is ws:
            st.active_ws = None


async def _handle_control(
    st: AppState, ws: WebSocket, pipeline: Pipeline, obj: dict
) -> None:
    """control 动作: flush（手动切段）/ set（改参数）。"""
    action = obj.get("action")
    if action == "flush":
        events = await pipeline.flush()
        for ev in events:
            if ev.get("type") == "_internal_vad_open":
                await _emit_to(st, ws, {"type": "status", "state": "speaking"})
            elif ev.get("type") == "_internal_vad_close":
                await _emit_to(st, ws, {"type": "status", "state": "listening"})
            elif not str(ev.get("type", "")).startswith("_internal"):
                await _emit_to(st, ws, ev)
    elif action == "set":
        k, v = obj.get("k"), obj.get("v")
        if k == "target_lang" and isinstance(v, str):
            pipeline.target_lang = v
            await _send(ws, {"type": "status", "state": "set", "detail": f"target_lang={v}"})
        elif k == "llm_profile" and isinstance(v, str):
            # 热切换 MT 档: 若该档模型已加载则即时生效，否则重启子进程
            async def _switch():
                try:
                    await st.mt.start(profile=v)
                    pipeline.profile = v
                    await _emit_to(st, ws, {"type": "status", "state": "llm_ready",
                                            "detail": f"profile={v}"})
                except Exception as e:  # noqa: BLE001
                    log.error("profile switch failed: %s", e)
                    await _emit_to(st, ws, {"type": "error", "code": "mt_failed",
                                            "msg": str(e)[:200]})
            asyncio.create_task(_switch())
        elif k == "background_text" and isinstance(v, str):
            pipeline.background = v
        elif k == "glossary" and isinstance(v, list):
            from .protocol import GlossaryPair

            pipeline.glossary.clear()
            pipeline.glossary.update(
                [GlossaryPair(**p) for p in v if isinstance(p, dict)]
            )


async def _emit_to(st: AppState, active_ws: WebSocket, ev: dict) -> None:
    """下行事件: 发给活跃连接，并镜像给所有 passive。"""
    text = json.dumps(ev, ensure_ascii=False)
    await active_ws.send_text(text)
    for p in list(st.passives):
        try:
            await p.send_text(text)
        except Exception:  # noqa: BLE001
            st.passives.discard(p)


async def _run_passive(ws: WebSocket) -> None:
    """只读镜像: 收活跃会话的下行事件（由 _emit_to 直接推送）。"""
    st = state
    st.passives.add(ws)
    try:
        while True:
            await ws.receive_text()  # 忽略客户端文本（心跳等）
    finally:
        st.passives.discard(ws)


@app.websocket("/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    assert state is not None
    st = state
    try:
        hello = await _recv_hello(ws)
    except (asyncio.TimeoutError, ValueError, json.JSONDecodeError) as e:
        await _send(ws, ErrorEvent(code="bad_hello", msg=str(e)).model_dump())
        await ws.close()
        return
    if not _check_token(hello):
        await _send(ws, ErrorEvent(code="auth_failed", msg="bad token").model_dump())
        await ws.close()
        return

    if hello.session.source_lang == "__passive__":
        # 观战模式（多方同看一副字幕, §3.2）
        await _send(
            ws,
            HelloAck(
                sample_rate=st.cfg.sample_rate,
                asr_model=Path(st.cfg.asr.model_path).name,
                mt_model=st.mt._model_name if st.mt else "",
                mt_profile=hello.session.llm_profile,
                role="passive",
            ).model_dump(),
        )
        await _run_passive(ws)
        return

    # 抢活跃位
    if st.active_ws is not None:
        await _send(
            ws, ErrorEvent(code="audio_busy", msg="another active stream exists").model_dump()
        )
        await ws.close()
        return

    if not (st.asr and st.asr.ready.is_set()):
        await _send(ws, ErrorEvent(code="not_ready", msg="ASR still loading").model_dump())
        await ws.close()
        return

    try:
        await _run_active(ws, hello)
    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        log.exception("active session crashed")
        try:
            await _send(ws, ErrorEvent(code="internal", msg=str(e)[:200]).model_dump())
        except Exception:  # noqa: BLE001
            pass
    finally:
        if st.active_pipeline:
            await st.active_pipeline.close()
            st.active_pipeline = None
        if st.active_ws is ws:
            st.active_ws = None


def main() -> None:
    ap = argparse.ArgumentParser(prog="rttrans-server")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--config", default=None, help="server_config.json 路径")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.getLogger().setLevel(args.log_level.upper())

    if args.host or args.port:
        # CLI 覆盖: 先加载默认配置再改
        cfg_path = Path(args.config) if args.config else ROOT / "server_config.json"
        cfg, _ = load_config(cfg_path)
        if args.host:
            cfg.host = args.host
        if args.port:
            cfg.port = args.port

    import uvicorn

    uvicorn.run(
        "rttrans_server.main:app",
        host=args.host or "127.0.0.1",
        port=args.port or 8010,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
