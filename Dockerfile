FROM python:3.11.9-slim

WORKDIR /app

# System deps: sentence-transformers/torch and onnxruntime need build tools
# for some transitive deps even when using slim base images
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# No fixed CMD yet — Phase 6's Streamlit entrypoint will set this.
# For now, run via: docker compose run --rm opscompanion <command>
CMD ["python"]