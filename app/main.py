"""Loopback API. Start with python -m app.main or manga-local-ocr."""

import asyncio
import logging
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager, suppress

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from app import __version__, launcher, llm_bridge
from app.cli import configure_logging, parse_args, startup_settings
from app.config import Settings
from app.model_manager import DownloadCancelled, ModelManager
from app.ocr.pipeline import InvalidImage, Pipeline
from app.ocr.runtime import auto_device, available_providers
from app.ocr.worker import DesktopWorker, run_request
from app.schemas import (
    Health,
    LLMChatRequest,
    LLMModelsRequest,
    LLMPullRequest,
    OCRRequest,
    OCRResponse,
)
from app.updater import UpdateChecker

__all__ = ["app", "configure_logging", "create_app", "main"]
log = logging.getLogger(__name__)
CLIENT = "ai-manga-translator"


def create_app(
    settings: Settings | None = None,
    *,
    idle_seconds: float = 0,
    isolated: bool = False,
    updater: UpdateChecker | None = None,
) -> FastAPI:
    """A positive timeout keeps the desktop server ready without pinning ONNX sessions."""

    async def load_pipeline(server: FastAPI):
        state = server.state
        try:
            factory = DesktopWorker if isolated else Pipeline
            state.pipeline = await asyncio.to_thread(factory, state.cfg, state.model_paths)
            state.last_device = state.pipeline.device
        except Exception:
            log.exception("Unable to load OCR models. Check model cache and restart.")
            state.failed = True

    def release_pipeline():
        state = server.state
        if isinstance(state.pipeline, DesktopWorker):
            state.pipeline.close()
        state.pipeline = None

    def release_idle_models():
        state = server.state
        state.idle_timer = None
        if not state.queue.locked() and state.pipeline is not None:
            state.last_device = state.pipeline.device
            release_pipeline()
            log.info("Released idle OCR sessions")

    async def initialize(server: FastAPI, manager: ModelManager):
        try:
            paths = await asyncio.to_thread(manager.ensure)
            if not manager.cancelled.is_set():
                server.state.model_paths = paths
                if not idle_seconds:
                    await load_pipeline(server)
        except DownloadCancelled:
            log.info("Model download cancelled")
        except Exception:
            log.exception("Unable to prepare OCR models. Check model cache and restart.")
            server.state.failed = True

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        cfg = server.state.cfg = settings or Settings.from_env()
        manager = server.state.manager = ModelManager(cfg)
        server.state.providers = available_providers()
        server.state.pipeline = None
        server.state.model_paths = None
        server.state.last_device = None
        server.state.idle_timer = None
        server.state.failed = False
        server.state.queue = asyncio.Lock()
        server.state.loading = None
        server.state.updater = updater or UpdateChecker()
        if cfg.check_updates and not cfg.skip_model_init:
            server.state.updater.check_async()
        if not cfg.skip_model_init:
            server.state.loading = asyncio.create_task(initialize(server, manager))
        try:
            yield
        finally:
            manager.cancelled.set()
            llm_bridge.cancel_pull()
            if server.state.loading:
                await server.state.loading
            if server.state.idle_timer:
                server.state.idle_timer.cancel()
            release_pipeline()

    server = FastAPI(title="AI Manga Local OCR", version=__version__, lifespan=lifespan)

    @server.middleware("http")
    async def extension_access(request: Request, call_next):
        cfg = server.state.cfg
        origins = request.headers.getlist("origin")
        if origins and (len(origins) != 1 or not cfg.allows(origins[0])):
            return JSONResponse({"detail": "Forbidden origin"}, status_code=403)
        if origins and request.method == "OPTIONS":
            if request.headers.get("access-control-request-method") not in ("GET", "POST"):
                return Response(status_code=403)
            response = Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Methods": "GET, POST",
                    "Access-Control-Allow-Headers": "Content-Type, X-MT-Client",
                    "Access-Control-Max-Age": "600",
                },
            )
        elif (
            origins
            and request.method == "POST"
            and request.headers.getlist("x-mt-client") != [CLIENT]
        ):
            response = JSONResponse({"detail": "Forbidden client"}, status_code=403)
        else:
            response = await call_next(request)
        # Windows PowerShell 5.1 otherwise decodes the Japanese/Korean JSON as Latin-1.
        if response.headers.get("Content-Type") == "application/json":
            response.headers["Content-Type"] = "application/json; charset=utf-8"
        if origins:
            response.headers["Access-Control-Allow-Origin"] = origins[0]
        response.headers.add_vary_header("Origin")
        return response

    def snapshot() -> Health:
        cfg = server.state.cfg
        pipeline = server.state.pipeline
        info = server.state.updater.snapshot()
        selected = "cpu" if cfg.device_mode == "cpu" else auto_device("detector")
        return Health(
            status="error" if server.state.failed else "ok",
            latest_version=info.latest_version,
            update_available=info.update_available,
            device=pipeline.device if pipeline else server.state.last_device or selected,
            available_providers=server.state.providers,
            engines={
                "detector": "paddleocr-det-v4",
                "ja": f"manga-ocr-onnx-{cfg.manga_ocr_precision}",
                "multilingual": "paddleocr-rec-v4-v5",
            },
            models_ready=not server.state.failed
            and (
                pipeline is not None or (idle_seconds > 0 and server.state.model_paths is not None)
            ),
            models_loaded=pipeline is not None,
            download_progress=server.state.manager.progress,
        )

    # The tray reads the same snapshot without issuing HTTP requests to a contested port.
    server.state.snapshot = snapshot

    @server.get("/health")
    async def health() -> Health:
        result = snapshot()
        if launcher.supported():
            try:
                result.browser_launch = launcher.enabled()
                result.ollama_installed = launcher.ollama_app() is not None
            except OSError:
                result.browser_launch = False
        return result

    @server.post("/ocr")
    async def ocr(
        payload: OCRRequest, response: Response, diagnostics: bool = False
    ) -> OCRResponse:
        if server.state.loading is None:
            raise HTTPException(503, "Model initialization is disabled.")
        await asyncio.shield(server.state.loading)
        async with server.state.queue:
            state = server.state
            if state.idle_timer:
                state.idle_timer.cancel()
                state.idle_timer = None
            if state.pipeline is None and state.model_paths is not None and not state.failed:
                await load_pipeline(server)
            if state.pipeline is None:
                raise HTTPException(503, "Models unavailable. Check server log and restart.")
            try:
                result, counts = await asyncio.to_thread(
                    run_request, state.pipeline, payload, diagnostics
                )
                if counts:
                    response.headers["X-MT-OCR-Counts"] = counts
                    response.headers["Access-Control-Expose-Headers"] = "X-MT-OCR-Counts"
                return result
            except BrokenProcessPool as exc:
                release_pipeline()
                log.exception("OCR worker stopped unexpectedly")
                raise HTTPException(503, "OCR worker stopped. Please retry.") from exc
            except InvalidImage as exc:
                raise HTTPException(422, str(exc)) from exc
            finally:
                if idle_seconds > 0 and state.pipeline is not None:
                    state.idle_timer = asyncio.get_running_loop().call_later(
                        idle_seconds, release_idle_models
                    )

    @server.exception_handler(llm_bridge.InvalidLLMURL)
    async def invalid_llm_url(request, exc):
        return JSONResponse(
            {
                "detail": "Use an HTTP base URL on 127.0.0.1 or localhost.",
                "code": "LOCAL_LLM_INVALID_URL",
            },
            status_code=400,
        )

    @server.exception_handler(llm_bridge.LLMOffline)
    async def llm_offline(request, exc):
        return JSONResponse(
            {
                "detail": "Check the local LLM server and port. Redirects are blocked.",
                "code": "LOCAL_LLM_OFFLINE",
            },
            status_code=502,
        )

    @server.exception_handler(llm_bridge.PullForbidden)
    async def pull_forbidden(request, exc):
        return JSONResponse(
            {
                "detail": "Only recommended Apache-2.0 models can be pulled automatically.",
                "code": "LOCAL_LLM_PULL_FORBIDDEN",
            },
            status_code=400,
        )

    @server.exception_handler(llm_bridge.PullBusy)
    async def pull_busy(request, exc):
        return JSONResponse(
            {
                "detail": "Another model download is already in progress.",
                "code": "LOCAL_LLM_PULL_BUSY",
            },
            status_code=409,
        )

    @server.get("/llm/discover")
    async def llm_discover(base_url: str | None = None) -> dict:
        return await llm_bridge.discover(base_url)

    @server.get("/llm/pull")
    async def llm_pull_status() -> dict:
        return llm_bridge.get_pull_status()

    @server.post("/llm/pull")
    async def llm_pull(request: LLMPullRequest) -> dict:
        return await asyncio.to_thread(llm_bridge.start_pull, request.model, request.base_url)

    @server.post("/llm/pull/cancel")
    async def llm_pull_cancel() -> dict:
        return await asyncio.to_thread(llm_bridge.cancel_pull)

    @server.post("/llm/models")
    async def llm_models(request: LLMModelsRequest) -> dict:
        return await asyncio.to_thread(llm_bridge.list_models, request.base_url, request.api_key)

    @server.post("/llm/chat")
    async def llm_chat(request: LLMChatRequest, client: Request) -> dict:
        # FastAPI has already consumed the JSON body. A closed browser fetch
        # must also release the open LLM request, not just its response.
        cancel = llm_bridge.ChatCancellation()

        async def watch_client():
            while (await client.receive())["type"] != "http.disconnect":
                pass
            cancel.cancel()

        watcher = asyncio.create_task(watch_client())
        try:
            return await asyncio.to_thread(
                llm_bridge.chat, request.base_url, request.api_key, request.payload, cancel
            )
        except asyncio.CancelledError:
            cancel.cancel()
            raise
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    return server


app = create_app()


def main(argv=None):
    try:
        cfg = startup_settings(parse_args(argv))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, proxy_headers=False, log_config=None)


if __name__ == "__main__":
    main()
