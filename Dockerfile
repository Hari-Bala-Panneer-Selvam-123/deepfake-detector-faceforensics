# ── Base image ──────────────────────────────────────────
# Python 3.10 slim — small but complete
FROM python:3.10-slim

# ── Set working directory ────────────────────────────────
WORKDIR /app

# ── Install system dependencies ──────────────────────────
# libgl1 and libglib2.0 are needed by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (Docker cache optimization) ──
# If requirements don't change, Docker reuses this layer
COPY requirements.txt .

# ── Install Python dependencies ──────────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ───────────────────────────────────
COPY src/ ./src/
COPY backend/ ./backend/
COPY models/best_model_finetuned.pth ./models/

# ── Expose Flask port ────────────────────────────────────
EXPOSE 5000

# ── Start Flask server ───────────────────────────────────
CMD ["python", "backend/app.py"]