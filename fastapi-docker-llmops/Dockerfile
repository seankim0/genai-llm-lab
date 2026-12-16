FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /service
COPY requirements.txt .
# CPU-only wheel keeps this educational inference image smaller than CUDA-enabled PyTorch.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir 'fastapi>=0.115,<1' 'uvicorn>=0.30,<1'
COPY app ./app
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
ENV MODEL_DIR=/models
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
