"""immich-mod: one address for Immich's machine learning (3003) and a status page (8080)."""
import asyncio
import logging
import os
import signal
from pathlib import Path

from aiohttp import web

from .router import Router, Settings
from .systemd import Units

STATIC = Path(__file__).parent / "static"


def ml_app(router):
    async def ping(_):
        status = await router.ping()
        return web.Response(text="pong" if status == 200 else "CPU service not ready", status=status)

    async def predict(request):
        body = await request.read()
        try:
            status, ctype, out = await router.predict(body, request.headers.get("Content-Type", ""))
        except Exception as e:
            return web.json_response({"detail": f"machine learning not reachable ({e.__class__.__name__})"},
                                     status=502)
        return web.Response(body=out, status=status, content_type=ctype.split(";")[0])

    async def root(_):
        return web.json_response({"message": "Immich ML (immich-mod)"})

    app = web.Application(client_max_size=512 * 1024 * 1024)
    app.add_routes([web.get("/", root), web.get("/ping", ping), web.post("/predict", predict)])
    return app


def status_app(router):
    async def index(_):
        return web.FileResponse(STATIC / "index.html")

    async def status(_):
        return web.json_response(await router.status())

    async def healthz(_):
        return web.json_response({"ok": True})

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/status", status), web.get("/healthz", healthz)])
    return app


async def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    router = Router(Settings(), Units())
    await router.start()
    runners = []
    for app, port in ((ml_app(router), int(os.environ.get("PORT", "3003"))),
                      (status_app(router), int(os.environ.get("STATUS_PORT", "8080")))):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", port).start()
        runners.append(runner)
    done = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, done.set)
    await done.wait()
    await router.stop()
    for runner in runners:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
