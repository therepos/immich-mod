# immich-mod

Immich, sharing one GPU with a local AI model.

Runs beside the unchanged official [Immich](https://github.com/immich-app/immich) images.
A day's new photos and every search run on the CPU. A large batch (a first scan, a phone's
whole camera roll) pauses the local model, runs on the GPU and starts the model again.

## Usage

Easiest: on the Docker VM, run `setup-immich.sh` from
[therepos/proxmox](https://github.com/therepos/proxmox). It installs everything, makes the
account and adds the photo folder.

By hand: `docker compose up -d` with this repo's `docker-compose.yml`, then open
`http://<host-ip>:3402`. Add `COMPOSE_PROFILES=gpu` on a machine with an NVIDIA GPU.

| Address | What |
|---|---|
| `http://<host-ip>:3402` | Immich |
| `http://<host-ip>:3403` | GPU sharing status: where work runs now, last GPU batches |

## Settings

All optional (`.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `COMPOSE_PROFILES` | *(blank)* | `gpu` starts the GPU machine-learning service. |
| `GPU_ENABLED` | `1` | `0`: everything runs on the CPU. |
| `BATCH_SIZE` | `50` | Photos in a row before a batch moves to the GPU. |
| `PAUSE_UNITS` | `llama.service` | systemd services stopped while a batch uses the GPU. Blank for none. |
| `IMMICH_DATA` | `/mnt/sec/apps/immich` | Uploads, database, model cache, helper state. |
| `PHOTOS_DIR` | `/mnt/sec/media/photos` | Existing photo folder, read-only in Immich at `/mnt/photos`. |
| `IMMICH_PORT` | `3402` | Immich. |
| `STATUS_PORT` | `3403` | Status page. |
| `DB_PASSWORD` | `postgres` | Letters and digits only. Set before the first start. |
| `DB_DATA` | `<IMMICH_DATA>/postgres` | Database folder. Must be a Linux disk, not a shared or Windows drive. |
| `IMMICH_VERSION` | `v4` | Immich release. |

## How it works

1. **One address:** Immich sends every photo and search to `immich-mod`, which passes it on.
2. **Small loads:** go to `immich-ml` (CPU). Searches always do.
3. **Batch:** after `BATCH_SIZE` photos in a row, `immich-mod` checks the GPU service answers,
   stops the services in `PAUSE_UNITS` over the host's D-Bus, and sends photos to `immich-ml-gpu`.
4. **Hand-back:** two minutes after the last photo, the GPU service has unloaded its models;
   `immich-mod` starts the services again.
5. **Stopped by someone else:** a service that was already stopped is never started. The batch
   waits up to 10 minutes for it to come back, then uses the GPU without it.
6. **Problems:** a photo the GPU service fails goes to the CPU; after 3 failures the batch
   finishes on the CPU and the GPU is left alone for 30 minutes.
7. **Never left stopped:** services are started again at batch end, on failure, on shutdown,
   and at the next start after a crash (`IMMICH_DATA/mod/stopped.json`).

## Structure

```
├── app/
│   ├── main.py
│   ├── router.py
│   ├── systemd.py
│   └── static/
│       └── index.html
├── tests/
│   └── test_router.py
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

1. **`main.py`:** the two listeners: machine learning (3003) and the status page (8080).
2. **`router.py`:** where each request goes, and the GPU hand-over.
3. **`systemd.py`:** stop, start and state of a service over D-Bus.
4. **Tests:** `pip install -r requirements-dev.txt && python -m pytest`.

## Resources

- [immich-app/immich](https://github.com/immich-app/immich)
