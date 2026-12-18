
# Zomato Order Intelligence Platform

FROM python:3.14-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

# Install CPU-only PyTorch
RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0

# Install pinned project dependencies
COPY requirements.txt .

RUN python -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Copy application after installing dependencies
COPY . .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
