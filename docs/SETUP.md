# Setup

## Requirements

- Docker and Docker Compose.
- An NVIDIA GPU with CUDA and the NVIDIA Container Toolkit.

Python dependencies are pinned in `uv.lock` and installed into the Docker image:

```bash
docker compose build
```

Rebuild the image after changing `pyproject.toml` or `uv.lock`.

## Local configuration

Create an untracked `.env` from the example and fill in only what your machine needs (dataset paths, checkpoints, tokens):

```bash
cp .env.example .env
```

## Data and checkpoints

Datasets, checkpoints, caches, logs and results are not in the repository. The Docker services expect them under `datasets/`, `checkpoints/`, `data/cache/`, `logs/`, `results/`, `hf_cache/`, `embeddings_cache/` and `wandb/`.

- Pre-training: ZuCo 2.0, Nieuwland et al. (EEGDash NM000228), SparrKULee and the listening tasks of JapanEEG (OpenNeuro ds007808).
- Fine-tuning and test: Broderick et al. (OpenNeuro ds004408).
- Download helpers: `scripts/download_eegdash_docker.sh`, `scripts/download_openneuro_eeg_docker.sh` and `scripts/download_sparrkulee_rclone_docker.sh`. `datasets_info/` holds notes on the layout of each corpus.

The MEG-XL checkpoint is expected at `checkpoints/baseline/meg-xl-med.ckpt` and the BioCodec tokenizer at `brainstorm/neuro_tokenizers/biocodec_ckpt.pt`.

## Running

See "Reproducing the experiments" in the [README](../README.md). To check the Docker configuration:

```bash
docker compose config > /tmp/eegxl_compose_config_check.txt
```

## License

See `LICENSE` and `LICENSE_MEGXL` before reusing code derived from MEG-XL.
