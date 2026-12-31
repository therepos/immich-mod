## Usage

Immich on the Docker VM, sharing one GPU with a local AI model.

## Structure

```
immich-mod
├── .github
│   └── workflows
├── AGENTS.md
├── app
├── tests
├── Dockerfile
├── docker-compose.yml
└── immich.env
```

- **workflows** - a change on `main` publishes the image once the tests pass.
- **app** - the helper between Immich and its photo analysis: a large batch pauses the local model and uses the GPU.
- **docker-compose.yml** - the whole stack. `setup-immich.sh` in therepos/proxmox installs it and makes the account.
- **immich.env** - the optional settings.

## Containers

```
immich
├── immich
├── immich-mod
├── immich-ml
├── immich-ml-gpu
├── immich-redis
└── immich-db
```

- **immich** - the app, at `http://<host-ip>:3402`.
- **immich-mod** - status page at `http://<host-ip>:3403`: where work runs now and the last GPU batches.
- **immich-ml-gpu** - starts only with `COMPOSE_PROFILES=gpu`, on a machine with an NVIDIA GPU.
- **immich-db** - the database, updated by hand, never by Watchtower.

## Settings

- **Batch** - photos in a row before a batch moves to the GPU: `BATCH_SIZE` (50). `GPU_ENABLED=0` keeps all on the CPU.
- **Pause** - services stopped while a batch uses the GPU, then started again: `PAUSE_UNITS` (`llama.service`).
- **Password** - letters and digits only, `postgres` unless set before the first start: `DB_PASSWORD`.
- **Database** - must sit on a Linux disk, not a shared or Windows drive: `DB_DATA` moves it.

## Data

```
/mnt/sec/apps/immich
├── library
├── postgres
├── model-cache
└── mod
/mnt/sec/media/photos
```

- **model-cache** - downloaded again when missing.
- **photos** - an existing photo folder, read-only in Immich at `/mnt/photos`.

## References

- [setup-immich.sh](https://github.com/therepos/proxmox)

## Resources

- [immich-app/immich](https://github.com/immich-app/immich)
