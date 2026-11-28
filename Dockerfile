# Harness 比赛镜像（linux/amd64，离线运行）
# 构建：scripts/build_image.ps1
# 入口：python /app/harness.py {describe|train|predict}
FROM --platform=linux/amd64 python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HARNESS_ROOT=/app \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    CONTEST_OMIT_TEMPERATURE=1 \
    CONTEST_PARALLEL_TRIALS=1

WORKDIR /app

COPY requirements.docker.txt /app/requirements.docker.txt
# contest-harness 不在 PyPI 上：从仓库自带的官方 tarball 安装（1.0.5）
COPY contest-harness-sdk-1.0.5.tar.gz /tmp/contest-harness.tar.gz
RUN pip install --no-cache-dir /tmp/contest-harness.tar.gz \
    && pip install --no-cache-dir -r /app/requirements.docker.txt \
    && rm -f /tmp/contest-harness.tar.gz

COPY harness.py contest_submission.py single_round_agent.py /app/
COPY baselines /app/baselines
COPY harness /app/harness
COPY config /app/config
COPY knowledge_base /app/knowledge_base
COPY prompts /app/prompts

RUN find /app -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && find /app -name "*.pyc" -delete

ENTRYPOINT ["python", "/app/harness.py"]
CMD ["describe"]
