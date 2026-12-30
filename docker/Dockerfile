# Ảnh cho phần Dask + dashboard: Python 3.12 + Java 17 (xem ghi chú về ảnh nền trong Dockerfile.bigdata).
FROM eclipse-temurin:17-jre-noble
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* && python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY . .
ENV PYTHONPATH=/app
