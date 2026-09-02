FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install "secsgem==0.3.0" "redis>=5" "asyncpg>=0.29" "fastapi>=0.110" "uvicorn>=0.29" "httpx>=0.27" \
    "numpy>=1.26,<2.3" "pandas>=2.2" "pillow>=10" "matplotlib>=3.8" "pytest>=8" "pytest-cov>=5" "ruff>=0.5"
COPY pyproject.toml ./
COPY fabsim ./fabsim
COPY tests ./tests
