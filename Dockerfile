FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-core.txt requirements.txt requirements-train.txt ./
ARG FULL_TRAINING=false
RUN if [ "$FULL_TRAINING" = "true" ]; then pip install --no-cache-dir -r requirements-train.txt; else pip install --no-cache-dir -r requirements.txt; fi
COPY creditlens.py schemas.py api.py app.py demo_data.py train.py support.py build_support_profile.py ./
# Generate an explicitly fictional model in the image; mount trusted historical
# artifacts at /app/outputs (build with FULL_TRAINING=true for external estimators).
RUN python train.py --demo --sample 3000 --trials 1
RUN useradd --create-home --uid 10001 creditlens && chown -R creditlens:creditlens /app
USER creditlens
EXPOSE 8501 8000
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true"]
