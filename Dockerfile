FROM python:3.11-slim

WORKDIR /app

# System deps for astropy/scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libffi-dev && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY api_requirements.txt .
RUN pip install --no-cache-dir -r api_requirements.txt

# Copy project
COPY . .

# Expose port
EXPOSE 8000

# Start server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
