# Notes for anyone changing this repo

`immich-mod` adds to the official Immich images; it never forks or patches them.

- **Contract with Immich:** the server calls `GET /ping` and `POST /predict` (multipart: `entries`
  JSON, then `image` or `text`) on its machine-learning address. `router.py` relies only on that.
  If Immich changes it, the router must still pass requests to the CPU service untouched.
- **Fail safe:** any doubt (GPU service down, D-Bus error, unknown request) means CPU. A service
  the router stopped is always started again; one it did not stop is never started.
- **Counting:** a photo is sent once per task (clip, facial-recognition, ocr), so photos in a
  streak = the highest per-task count. Searches (`text`) never count and never use the GPU.
- **Timing:** `RELEASE_SECONDS` (120) must stay above the GPU service's
  `MACHINE_LEARNING_MODEL_TTL` (60) plus its poll (10): the GPU service exits its worker when
  idle, which is what empties the GPU before the paused service starts again.
- **setup-immich.sh** (therepos/proxmox) downloads `docker-compose.yml` from `main` and writes
  the `.env`; keep variable names and container names in step with it.
- Tests use stand-in services and a stand-in systemd; run them before pushing. CI builds the
  image only when they pass.
- No model names, tokens or LAN addresses in commits, comments or docs.
