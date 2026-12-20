"""The router against stand-in CPU/GPU services and a stand-in systemd."""
import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from app.router import Router, Settings, classify


def body(task="clip", image=True):
    entries = json.dumps({task: {"visual": {"modelName": "m"}}})
    part = ('Content-Disposition: form-data; name="image"; filename="blob"\r\n'
            'Content-Type: application/octet-stream\r\n\r\nJPEG' if image else
            'Content-Disposition: form-data; name="text"\r\n\r\nbeach')
    return (f'--X\r\nContent-Disposition: form-data; name="entries"\r\n\r\n{entries}\r\n'
            f'--X\r\n{part}\r\n--X--\r\n').encode()


CTYPE = "multipart/form-data; boundary=X"


class FakeUnits:
    def __init__(self, **states):
        self.states = dict(states)
        self.calls = []
        self.fail_stop = False

    def state(self, unit):
        return self.states.get(unit, "missing")

    def stop(self, unit):
        if self.fail_stop:
            raise RuntimeError("no bus")
        self.calls.append(("stop", unit))
        self.states[unit] = "inactive"

    def start(self, unit):
        self.calls.append(("start", unit))
        self.states[unit] = "active"


class Backend:
    """A stand-in machine-learning service that counts what it gets."""

    def __init__(self, name):
        self.name, self.hits, self.status, self.runner = name, 0, 200, None

    async def start(self):
        async def ping(_):
            return web.Response(text="pong")

        async def predict(request):
            await request.read()
            self.hits += 1
            return web.json_response({"from": self.name}, status=self.status)

        app = web.Application()
        app.add_routes([web.get("/ping", ping), web.post("/predict", predict)])
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = "http://127.0.0.1:%d" % site._server.sockets[0].getsockname()[1]

    async def close(self):
        await self.runner.cleanup()


@pytest.fixture
async def rig(tmp_path):
    cpu, gpu = Backend("cpu"), Backend("gpu")
    await cpu.start()
    await gpu.start()
    made = []

    async def make(units=None, **over):
        opts = dict(cpu_url=cpu.url, gpu_url=gpu.url, gpu_enabled=True, batch_size=5,
                    units=["llama.service"], streak_gap=0.6, release_seconds=0.5, foreign_wait=1.0,
                    cooldown=60, stop_wait=1, state_dir=tmp_path, tick=0.05)
        opts.update(over)
        r = Router(Settings(**opts), units if units is not None else FakeUnits(**{"llama.service": "active"}))
        await r.start()
        made.append(r)
        return r

    yield make, cpu, gpu
    for r in made:
        await r.stop()
    await cpu.close()
    await gpu.close()


async def send(r, n, **kw):
    out = []
    for _ in range(n):
        out.append(await r.predict(body(**kw), CTYPE))
    return out


async def until(cond, timeout=3.0):
    for _ in range(int(timeout / 0.02)):
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached")


def test_classify():
    assert classify(body("clip")) == (True, ["clip"])
    assert classify(body("facial-recognition")) == (True, ["facial-recognition"])
    assert classify(body("clip", image=False)) == (False, ["clip"])
    assert classify(b"junk") == (False, [])


async def test_small_load_stays_on_cpu(rig):
    make, cpu, gpu = rig
    r = await make()
    await send(r, 4)
    await asyncio.sleep(0.3)
    assert (cpu.hits, gpu.hits, r.mode) == (4, 0, "cpu")
    assert r.units.calls == []


async def test_each_photo_counts_once_across_tasks(rig):
    make, cpu, gpu = rig
    r = await make()
    for task in ("clip", "facial-recognition", "ocr"):
        await send(r, 4, task=task)  # 12 requests, 4 photos
    await asyncio.sleep(0.3)
    assert r.photos == 4 and r.mode == "cpu" and gpu.hits == 0


async def test_batch_pauses_runs_on_gpu_and_resumes(rig):
    make, cpu, gpu = rig
    r = await make()
    await send(r, 5)
    await until(lambda: r.mode == "gpu")
    assert r.units.calls == [("stop", "llama.service")]
    assert json.loads((r.s.state_dir / "stopped.json").read_text()) == ["llama.service"]
    out = await send(r, 3)
    assert gpu.hits == 3 and json.loads(out[0][2]) == {"from": "gpu"}
    await until(lambda: r.mode == "cpu")
    assert r.units.calls == [("stop", "llama.service"), ("start", "llama.service")]
    assert json.loads((r.s.state_dir / "stopped.json").read_text()) == []
    assert r.history[-1]["paused"] == ["llama.service"] and r.history[-1]["requests"] == 3
    await send(r, 2)  # the next few photos are a small load again
    assert r.mode == "cpu" and cpu.hits == 7


async def test_searches_never_use_the_gpu(rig):
    make, cpu, gpu = rig
    r = await make()
    await send(r, 10, image=False)
    await asyncio.sleep(0.3)
    assert r.mode == "cpu" and gpu.hits == 0
    await send(r, 5)
    await until(lambda: r.mode == "gpu")
    before = cpu.hits
    await send(r, 2, image=False)
    assert cpu.hits == before + 2 and gpu.hits == 0


async def test_gpu_off_or_missing(rig):
    make, cpu, gpu = rig
    for over in ({"gpu_enabled": False}, {"gpu_url": ""}):
        r = await make(**over)
        await send(r, 8)
        await asyncio.sleep(0.3)
        assert r.mode == "cpu" and gpu.hits == 0 and r.units.calls == []


async def test_no_service_to_pause_uses_gpu_directly(rig):
    make, cpu, gpu = rig
    r = await make(units=FakeUnits())  # llama.service is not installed
    await send(r, 5)
    await until(lambda: r.mode == "gpu")
    await send(r, 2)
    assert gpu.hits == 2 and r.units.calls == []
    await until(lambda: r.mode == "cpu")
    assert r.units.calls == []


async def test_service_stopped_by_someone_else_is_never_started(rig):
    make, cpu, gpu = rig
    units = FakeUnits(**{"llama.service": "inactive"})
    r = await make(units=units, streak_gap=5)
    await send(r, 5)
    await asyncio.sleep(0.4)
    assert r.mode == "pausing" and gpu.hits == 0  # waits first: the GPU may be in use
    await until(lambda: r.mode == "gpu", timeout=4)
    await send(r, 2)
    assert gpu.hits == 2
    await until(lambda: r.mode == "cpu")
    assert units.calls == [] and units.states["llama.service"] == "inactive"


async def test_service_that_comes_back_while_waiting_is_paused(rig):
    make, cpu, gpu = rig
    units = FakeUnits(**{"llama.service": "inactive"})
    r = await make(units=units, streak_gap=5, foreign_wait=30)
    await send(r, 5)
    await until(lambda: r.mode == "pausing")
    units.states["llama.service"] = "active"  # the other user is done
    await until(lambda: r.mode == "gpu", timeout=4)
    assert units.calls == [("stop", "llama.service")]
    await until(lambda: r.mode == "cpu")
    assert units.calls[-1] == ("start", "llama.service")


async def test_gpu_failures_fall_back_to_cpu(rig):
    make, cpu, gpu = rig
    r = await make(release_seconds=30)
    await send(r, 5)
    await until(lambda: r.mode == "gpu")
    gpu.status = 500
    before = cpu.hits
    out = await send(r, 3)
    assert all(json.loads(o[2]) == {"from": "cpu"} for o in out) and cpu.hits == before + 3
    await until(lambda: r.mode == "cpu")
    assert r.units.calls[-1] == ("start", "llama.service")
    gpu.status = 200
    await send(r, 8)  # no new attempt during the cooldown
    await asyncio.sleep(0.3)
    assert r.mode == "cpu" and r.units.calls.count(("stop", "llama.service")) == 1


async def test_gpu_service_down_pauses_nothing(rig):
    make, cpu, gpu = rig
    r = await make(gpu_url="http://127.0.0.1:9")
    await send(r, 6)
    await until(lambda: r.no_gpu_until > 0)
    await until(lambda: r.mode == "cpu")
    assert cpu.hits == 6 and r.units.calls == []


async def test_systemd_failure_stays_on_cpu(rig):
    make, cpu, gpu = rig
    units = FakeUnits(**{"llama.service": "active"})
    units.fail_stop = True
    r = await make(units=units)
    await send(r, 6)
    await asyncio.sleep(0.5)
    await until(lambda: r.mode == "cpu")
    assert gpu.hits == 0 and cpu.hits == 6


async def test_shutdown_starts_what_it_stopped(rig):
    make, cpu, gpu = rig
    r = await make(release_seconds=30)
    await send(r, 5)
    await until(lambda: r.mode == "gpu")
    await r.stop()
    assert r.units.calls == [("stop", "llama.service"), ("start", "llama.service")]


async def test_crash_recovery_starts_service_on_next_start(rig, tmp_path):
    make, cpu, gpu = rig
    (tmp_path / "stopped.json").write_text('["llama.service"]')
    units = FakeUnits(**{"llama.service": "inactive"})
    r = await make(units=units)
    assert units.calls == [("start", "llama.service")] and r.stopped == []


async def test_status(rig):
    make, cpu, gpu = rig
    r = await make()
    s = await r.status()
    assert s["mode"] == "cpu" and s["gpu"] == "on" and s["batch_size"] == 5
    assert s["units"] == [{"unit": "llama.service", "state": "active", "paused_by_us": False}]


async def test_http_front(rig, tmp_path):
    from app.main import ml_app, status_app
    make, cpu, gpu = rig
    r = await make()
    runner = web.AppRunner(ml_app(r))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = "http://127.0.0.1:%d" % site._server.sockets[0].getsockname()[1]
    srunner = web.AppRunner(status_app(r))
    await srunner.setup()
    ssite = web.TCPSite(srunner, "127.0.0.1", 0)
    await ssite.start()
    surl = "http://127.0.0.1:%d" % ssite._server.sockets[0].getsockname()[1]
    async with aiohttp.ClientSession() as s:
        async with s.get(url + "/ping") as resp:
            assert (resp.status, await resp.text()) == (200, "pong")
        form = aiohttp.FormData()
        form.add_field("entries", json.dumps({"clip": {"visual": {"modelName": "m"}}}))
        form.add_field("image", b"JPEG", filename="blob")
        async with s.post(url + "/predict", data=form) as resp:
            assert resp.status == 200 and await resp.json() == {"from": "cpu"}
        async with s.get(surl + "/status") as resp:
            assert (await resp.json())["totals"]["cpu"] == 1
        assert r.counts == {"clip": 1}  # a real multipart body is read correctly
        async with s.get(surl + "/") as resp:
            assert "Immich GPU sharing" in await resp.text()
    await runner.cleanup()
    await srunner.cleanup()
