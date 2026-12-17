# High-Performance Parallel Similarity Search & Materials Property Prediction

A hybrid **C++ (OpenMP + MPI)** high-performance computing engine paired with a **Machine Learning** property prediction pipeline and **Dockerized Streamlit** web application for querying ~1.1M materials records from the AFLOW database.

## Architecture & Key Features
- **Hybrid Parallel Search Engine (`hpc/similarity_search.cpp`):** Implements distributed-memory (**MPI**) and shared-memory (**OpenMP**) parallel Euclidean distance search across ~1.1 million materials vectors using parallel file-offset seeking (`MPI_File_seek` / chunked partitioning) to eliminate master-node I/O bottlenecks.
- **ML Property Prediction (`artifacts/`):** Pretrained regression/classification pipelines predicting crystal and material properties from compound and lattice descriptors.
- **Interactive Web Interface (`app/app.py`):** Streamlit frontend allowing real-time nearest-neighbor material similarity queries and property inference.
- **Containerized Cloud Deployment (`Dockerfile`, `docker-compose.yml`):** Packaged for reproducible multi-core execution on **AWS EC2 (Ubuntu)**.

## Repository Structure
- `hpc/` — C++17 OpenMP/MPI similarity search source code and `Makefile`
- `app/` — Streamlit web application
- `artifacts/` — Serialized Scikit-Learn/Joblib preprocessing and prediction models
- `notebooks/` — Training, preprocessing, and parallel speedup benchmarking notebook

## Quick Start (Docker)
```bash
docker-compose up --build