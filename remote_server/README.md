# Remote GPU Server Deployment (24 GB+ VRAM)

Run the exact same `server.py` on a cloud or lab GPU with >= 24 GB VRAM (RTX 3090 / 4090, L4, A10G, A100) in full unquantized `bfloat16` precision, then point your local Playground UI to it.

## Option A: Direct Python / Uvicorn on a GPU VM (RunPod, Lambda, HPC)

```bash
pip install -r requirements.txt
export CELLGEMMA_LOAD_MODE=bf16
export CELLGEMMA_API_ONLY=1
export CELLGEMMA_PRELOAD=1
export CELLGEMMA_API_KEY="change-me-to-a-strong-secret"
uvicorn server:app --host 0.0.0.0 --port 8000
```

If using SSH port forwarding instead of exposing port 8000 publicly:

```bash
ssh -N -L 8001:127.0.0.1:8000 user@your-gpu-host
```

Then in your local Playground UI, click the top-right **Backend** pill, switch to **Remote GPU Server**, enter `http://127.0.0.1:8001` (and your `CELLGEMMA_API_KEY` if set), and click **Apply & Test Connection**.

## Option B: Docker

From the repository root:

```bash
docker build -f remote_server/Dockerfile -t cellgemma-server .
docker run --gpus all -p 8000:8000 \
  -e CELLGEMMA_API_KEY="change-me-to-a-strong-secret" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  cellgemma-server
```
