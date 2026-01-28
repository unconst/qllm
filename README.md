# Quasar

Inference verification subnet. Miners submit Docker images with optimized inference servers. Validators benchmark throughput while verifying correctness via logit comparison.

Containers run in an **isolated network** with no internet access - miners cannot call external APIs or download models at runtime. Everything must be baked into the Docker image.

## Install

Requires [uv](https://docs.astral.sh/uv/):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Validators

```bash
cp env.example .env   # edit with your wallet/hotkey/network
uv pip install -e .
quasar validate
```

Or via Docker:
```bash
docker compose up -d
```

## Miners

```bash
uv pip install -e .
quasar mine
```

## List Submissions

```bash
quasar list
```
