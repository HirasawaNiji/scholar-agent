# ScholarAgent: conversational academic writing copilot
# Single image serves the FastAPI backend; pair with docker-compose for the UI.

FROM python:3.11-slim

# XeLaTeX + CJK fonts (ctex needs xelatex engine); ghostscript for PDF tooling.
# texlive-lang-chinese is the largest package (~1.5 GB installed) and is what
# makes the image slow to build - cached layers help.
RUN apt-get update && apt-get install -y --no-install-recommends \
        texlive-xetex \
        texlive-lang-chinese \
        texlive-fonts-recommended \
        texlive-latex-extra \
        fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency layer (cached unless pyproject changes)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Embedding model: bake into the image (offline-friendly) or mount a volume.
# Pre-fetch with scripts/download_model.py and COPY it, or rely on the
# default HuggingFace download at first Library construction.

# Runtime directories live in volumes so generated PDFs survive container restarts.
VOLUME ["/app/data", "/app/workspace"]

ENV LLM_BASE_URL=https://api.deepseek.com \
    LLM_MODEL=deepseek-chat \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "scholar_agent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
