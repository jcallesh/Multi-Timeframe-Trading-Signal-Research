FROM python:3.12-slim

# Prevent Python from creating .pyc files and show the logs right away
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Start FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

# Build and run it from the repo folder
# docker build -t trading-api .
# docker run -p 8000:8000 trading-api
