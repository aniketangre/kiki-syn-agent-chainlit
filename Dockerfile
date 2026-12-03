FROM python:3.11-slim

WORKDIR /app

# System libs needed by psycopg (libpq) and lxml/pdfplumber
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq-dev \
        gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY agent.py app.py chainlit.md ./
COPY tools/ tools/
COPY config/ config/
COPY scripts/ scripts/

# Cloud Run injects PORT; Chainlit must bind to 0.0.0.0
ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "chainlit run app.py --host 0.0.0.0 --port $PORT"]
