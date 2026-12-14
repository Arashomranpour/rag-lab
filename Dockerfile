# One image for the API and the dashboard (different command).
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/models HF_HUB_DISABLE_IMPLICIT_TOKEN=1 RAGLAB_DATA_DIR=/data
WORKDIR /app

ARG EXTRAS="--extra faiss --extra embed --extra dashboard --extra chroma"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project $EXTRAS

COPY app ./app
COPY eval ./eval
COPY configs ./configs
COPY dashboard ./dashboard
COPY results ./results
COPY docker/entrypoint.sh /entrypoint.sh
RUN uv sync --frozen --no-dev $EXTRAS && chmod +x /entrypoint.sh

# bake the embedding and reranker models into the image so cold starts never download
RUN .venv/bin/python -c "from app.stores.embed import FastEmbedder; FastEmbedder(); \
from app.retrieval import CrossEncoderReranker; CrossEncoderReranker()"

# optional seed indexes for the demo tenant (built with: python -m scripts.seed_demo --out seed)
COPY seed /seed

RUN useradd -u 1000 -m app && mkdir -p /data && chown -R app /data /app /models
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000 8501
ENTRYPOINT ["/entrypoint.sh"]
CMD ["api"]
