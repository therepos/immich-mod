"""Decides where Immich's machine-learning work runs.

Immich sends every photo it analyses, and every search, to one address. This
router answers there and passes each request on:

- small loads go to the CPU service, so nothing else is disturbed;
- once BATCH_SIZE photos have arrived in a row, it stops the services in
  PAUSE_UNITS (a local model holding the GPU), sends photos to the GPU service,
  and starts those services again when the batch is done.

Rules it never breaks: a service it stopped is always started again (batch end,
failure, shutdown, or the next start after a crash), a service someone else
stopped is never started, and any GPU problem falls back to the CPU.
"""
import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

import aiohttp

log = logging.getLogger("immich-mod")

RUNNING = ("active", "activating", "reloading")
_ENTRIES = re.compile(rb'name="entries"[^\r\n]*\r\n(?:[^\r\n]+\r\n)*\r\n(.*?)\r\n--', re.S)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


class Settings:
    def __init__(self, **over):
        env = os.environ.get
        self.cpu_url = (env("CPU_URL") or "http://immich-ml-cpu:3003").rstrip("/")
        self.gpu_url = (env("GPU_URL") or "").rstrip("/")
        self.gpu_enabled = (env("GPU_ENABLED") or "1").lower() in ("1", "true", "on", "yes")
        self.batch_size = max(1, _env_int("BATCH_SIZE", 50))
        self.units = [u.strip() for u in (env("PAUSE_UNITS") or "").split(",") if u.strip()]
        self.streak_gap = _env_int("STREAK_GAP", 60)          # seconds between photos of one batch
        self.release_seconds = _env_int("RELEASE_SECONDS", 120)  # idle on the GPU before it is given back
        self.foreign_wait = _env_int("FOREIGN_WAIT", 600)     # wait for a service someone else stopped
        self.cooldown = _env_int("COOLDOWN_SECONDS", 1800)    # no GPU after a GPU problem
        self.stop_wait = _env_int("STOP_WAIT", 90)
        self.timeout = _env_int("BACKEND_TIMEOUT", 900)
        self.state_dir = Path(env("STATE_DIR") or "/state")
        self.tick = 1.0
        for k, v in over.items():
            setattr(self, k, v)

    @property
    def gpu_possible(self):
        return bool(self.gpu_url) and self.gpu_enabled


def classify(body):
    """(has_image, tasks) of a /predict request. Unknown shapes count as no image."""
    head = body[:8192]
    tasks = []
    m = _ENTRIES.search(head)
    if m:
        try:
            tasks = sorted(json.loads(m.group(1)).keys())
        except (ValueError, AttributeError):
            tasks = []
    return b'name="image"' in head, tasks


class Router:
    def __init__(self, settings, units, session=None, clock=time.monotonic):
        self.s = settings
        self.units = units
        self.session = session
        self.clock = clock
        self.mode = "cpu"            # cpu | pausing | gpu | releasing
        self.note = ""               # plain reason shown on the status page
        self.mode_since = time.time()
        self.stopped = []            # units this router stopped and owes a start
        self.counts = {}             # task -> requests in the current streak
        self.last_image = None
        self.last_gpu = None
        self.gpu_active = 0
        self.gpu_fails = 0
        self.no_gpu_until = 0.0
        self.want_gpu = False
        self.batch = None            # the batch running on the GPU
        self.totals = {"cpu": 0, "gpu": 0, "fallbacks": 0}
        self.history = []
        self._task = None
        self._state_file = self.s.state_dir / "stopped.json"
        self._history_file = self.s.state_dir / "history.json"

    # --- lifecycle ---------------------------------------------------------------

    async def start(self):
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.s.timeout))
        try:
            self.history = json.loads(self._history_file.read_text())[-20:]
        except (OSError, ValueError):
            self.history = []
        try:  # a crash while a service was stopped: start it again now
            left = json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            left = []
        if left:
            log.warning("starting services left stopped by an earlier run: %s", ", ".join(left))
            self.stopped = list(left)
            await self._start_all()
        log.info("CPU service %s; GPU service %s; batch size %d; may pause: %s", self.s.cpu_url,
                 self.s.gpu_url if self.s.gpu_possible else "off", self.s.batch_size,
                 ", ".join(self.s.units) or "nothing")
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        await self._start_all()  # never leave a service stopped
        if self.session:
            await self.session.close()

    # --- requests ----------------------------------------------------------------

    async def ping(self):
        try:
            async with self.session.get(self.s.cpu_url + "/ping", timeout=aiohttp.ClientTimeout(total=5)) as r:
                return r.status
        except Exception:
            return 503

    async def predict(self, body, content_type):
        has_image, tasks = classify(body)
        if has_image:
            self._count(tasks)
        if has_image and self.mode == "gpu":
            self.gpu_active += 1
            try:
                out = await self._send(self.s.gpu_url, body, content_type)
            except Exception as e:
                out = None
                log.warning("GPU service failed (%s); sending this photo to the CPU", e.__class__.__name__)
            finally:
                self.gpu_active -= 1
                self.last_gpu = self.clock()
            if out is not None and out[0] < 500:
                self.gpu_fails = 0
                self.totals["gpu"] += 1
                if self.batch:
                    self.batch["requests"] += 1
                return out
            self.gpu_fails += 1
            self.totals["fallbacks"] += 1
        out = await self._send(self.s.cpu_url, body, content_type)
        self.totals["cpu"] += 1
        return out

    async def _send(self, base, body, content_type):
        async with self.session.post(base + "/predict", data=body,
                                     headers={"Content-Type": content_type}) as r:
            return r.status, r.headers.get("Content-Type", "application/json"), await r.read()

    def _count(self, tasks):
        now = self.clock()
        if self.last_image is None or now - self.last_image > self.s.streak_gap:
            self.counts = {}
        self.last_image = now
        for t in tasks or ["?"]:
            self.counts[t] = self.counts.get(t, 0) + 1
        if self.batch:
            self.batch["photos"] = max(self.batch["photos"], self.photos)
        if (self.mode == "cpu" and self.s.gpu_possible and self.photos >= self.s.batch_size
                and now >= self.no_gpu_until):
            self.want_gpu = True

    @property
    def photos(self):
        """Photos in the current streak: each photo is sent once per task."""
        return max(self.counts.values(), default=0)

    def _streak_over(self):
        return self.last_image is None or self.clock() - self.last_image > self.s.streak_gap

    # --- GPU hand-over -----------------------------------------------------------

    async def _loop(self):
        while True:
            await asyncio.sleep(self.s.tick)
            try:
                if self.mode == "cpu" and self.want_gpu:
                    self.want_gpu = False
                    await self._acquire()
                elif self.mode == "gpu":
                    if self.gpu_fails >= 3:
                        await self._release("The GPU service failed 3 times; the rest runs on the CPU.",
                                            cooldown=True)
                    elif (self.gpu_active == 0
                          and self.clock() - max(self.last_gpu or 0, self.last_image or 0) > self.s.release_seconds):
                        await self._release("")
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("GPU hand-over failed; staying on the CPU")
                await self._release("The GPU hand-over failed; this batch runs on the CPU.", cooldown=True)

    def _set(self, mode, note=""):
        if mode != self.mode:
            self.mode_since = time.time()
        self.mode, self.note = mode, note

    async def _unit(self, call, unit):
        return await asyncio.to_thread(getattr(self.units, call), unit)

    async def _gpu_ready(self):
        try:
            async with self.session.get(self.s.gpu_url + "/ping", timeout=aiohttp.ClientTimeout(total=10)) as r:
                return r.status == 200
        except Exception:
            return False

    async def _acquire(self):
        self._set("pausing", "A large batch arrived. Freeing the GPU.")
        if not await self._gpu_ready():  # checked first, so nothing is stopped for a GPU service that is not there
            return await self._release("The GPU service is not running; this batch runs on the CPU.", cooldown=True)
        foreign = []
        for unit in self.s.units:
            state = await self._unit("state", unit)
            if state == "missing":
                continue
            if state in RUNNING:
                await self._pause(unit)
            else:
                foreign.append(unit)
        # A service someone else stopped: they may be using the GPU. Wait for it to come back.
        deadline = self.clock() + self.s.foreign_wait
        while foreign and self.clock() < deadline:
            self._set("pausing", f"{', '.join(foreign)} was stopped by someone else. Waiting before using the GPU.")
            if self._streak_over():
                return await self._release("")
            await asyncio.sleep(min(10, self.s.tick * 10))
            for unit in list(foreign):
                if await self._unit("state", unit) in RUNNING:
                    await self._pause(unit)
                    foreign.remove(unit)
        if self._streak_over():
            return await self._release("")
        self.gpu_fails = 0
        self.last_gpu = self.clock()
        self.batch = {"start": time.time(), "photos": self.photos, "requests": 0,
                      "paused": list(self.stopped)}
        self._set("gpu", "Running a batch on the GPU.")
        log.info("batch on the GPU (paused: %s)", ", ".join(self.stopped) or "nothing")

    async def _pause(self, unit):
        log.info("stopping %s to free the GPU", unit)
        self.stopped.append(unit)  # recorded first, so a crash mid-stop still starts it again
        self._save_stopped()
        await self._unit("stop", unit)
        deadline = self.clock() + self.s.stop_wait
        while await self._unit("state", unit) not in ("inactive", "failed"):
            if self.clock() > deadline:
                raise RuntimeError(f"{unit} did not stop within {self.s.stop_wait} s")
            await asyncio.sleep(min(1, self.s.tick))

    async def _release(self, note, cooldown=False):
        self._set("releasing", note or "Batch done. Giving the GPU back.")
        if cooldown:
            self.no_gpu_until = self.clock() + self.s.cooldown
        while self.gpu_active:  # let photos already on the GPU finish
            await asyncio.sleep(min(1, self.s.tick))
        await self._start_all()
        if self.batch:
            b = self.batch
            self.history.append({"start": int(b["start"]), "seconds": int(time.time() - b["start"]),
                                 "photos": b["photos"], "requests": b["requests"], "paused": b["paused"],
                                 "note": note})
            self.history = self.history[-20:]
            self._write(self._history_file, self.history)
            log.info("batch done: about %d photos in %d s", b["photos"], time.time() - b["start"])
        self.batch = None
        self.counts = {}
        self.want_gpu = False
        self.gpu_fails = 0
        self._set("cpu", note)

    async def _start_all(self):
        for unit in list(self.stopped):
            for attempt in range(3):
                try:
                    await self._unit("start", unit)
                    log.info("started %s again", unit)
                    self.stopped.remove(unit)
                    break
                except Exception as e:
                    log.error("could not start %s (attempt %d): %r", unit, attempt + 1, e)
                    await asyncio.sleep(min(5, self.s.tick * 5))
        self._save_stopped()

    def _save_stopped(self):
        self._write(self._state_file, self.stopped)

    def _write(self, path, data):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(path)
        except OSError as e:
            log.error("could not write %s: %r", path, e)

    # --- status ------------------------------------------------------------------

    async def status(self):
        units = []
        for unit in self.s.units:
            try:
                state = await self._unit("state", unit)
            except Exception as e:
                state = "unknown (" + e.__class__.__name__ + ")"
            units.append({"unit": unit, "state": state, "paused_by_us": unit in self.stopped})
        wait = max(0, int(self.no_gpu_until - self.clock()))
        return {"mode": self.mode, "note": self.note, "since": int(self.mode_since),
                "gpu": "on" if self.s.gpu_possible else "off", "gpu_wait_seconds": wait,
                "batch_size": self.s.batch_size, "streak_photos": 0 if self._streak_over() else self.photos,
                "batch": self.batch, "units": units, "totals": self.totals,
                "history": self.history}
