FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU only torch keeps the image small. It satisfies the torch pins in requirements.txt
COPY requirements.txt .
RUN grep -E '^(torch|torchvision)==' requirements.txt > torch-requirements.txt \
    && pip install --no-cache-dir -r torch-requirements.txt \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# download the pretrained weights now so containers do not download on start.
# The model names come from models/config.json so they always match the trained
# models, and this happens before the code is copied, so a code change does not
# download the 1.5 GB of weights again. Same calls as features._load_clip and
# features._load_voice_pipeline, so they find the weights in the cache.
ENV HF_HOME=/app/hf-cache
COPY models/config.json models/config.json
RUN python -c "import json, open_clip; from transformers import pipeline; \
config = json.load(open('models/config.json')); \
open_clip.create_model_and_transforms(config['clip_model'], pretrained=config['clip_pretrained']); \
pipeline('audio-classification', model=config['voice_model_id'])"
ENV HF_HUB_OFFLINE=1
# fewer malloc arenas, so memory freed by torch is not stranded in many pools on a 2 GB server
ENV MALLOC_ARENA_MAX=2

COPY src/ src/
COPY models/ models/

EXPOSE 8000
# no access log, it would store client IPs. api.py logs requests without them
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
