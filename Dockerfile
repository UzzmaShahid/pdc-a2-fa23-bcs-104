FROM python:3.11-slim
WORKDIR /app

# CPU-only PyTorch (much smaller than the GPU version; the app doesn't need a GPU)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app.py + model.pt + metrics.json
COPY app/ .

EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "1", "--threads", "4", "--timeout", "120", "app:app"]