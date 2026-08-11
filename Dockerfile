FROM python:3.10-slim

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose port
EXPOSE 8000

# Run uvicorn
CMD ["uvicorn", "ABTalksHackathon.main:app", "--host", "0.0.0.0", "--port", "8000"]
