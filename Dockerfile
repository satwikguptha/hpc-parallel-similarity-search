FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=2 \
    PMIX_MCA_gds=hash

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    openmpi-bin \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hpc/ ./hpc/
COPY app/ ./app/
COPY artifacts/ ./artifacts/

RUN make -C /app/hpc

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]