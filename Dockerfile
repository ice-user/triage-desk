FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY triage/ triage/
COPY api/ api/
COPY web/ web/
COPY data/ data/
# Train at build time so the image is self-contained and reproducible (~40 s)
RUN python -m triage.train --data data/tickets_raw.csv

# The LLM agent is configured at runtime, never baked into the image:
#   docker run -e GROQ_API_KEY=... (optional: -e LLM_MODEL=... -e LLM_BASE_URL=...)
# Render and most hosts pass $PORT; Hugging Face Spaces expects 7860; locally defaults to 8000
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
