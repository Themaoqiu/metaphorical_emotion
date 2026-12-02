# Image for submitted annotation / training jobs.
# Build on the submit host (linux/amd64), push to ECR, reference by digest.
# Nightly, pinned by digest. Qwen3.8-Flash-Next needs vllm/models/qwen4_exp
# (hyperconnection layers), which is on main but in no tagged release yet:
# v0.34.0 fails with "weights were not initialized from checkpoint:
# ...mlp_hyper_connection...". The model's own vLLM recipe says to use the
# latest build for this reason. Re-pin deliberately when upgrading.
FROM vllm/vllm-openai:nightly@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d

WORKDIR /opt/app

# Only the lightweight deps; vLLM and torch come from the base image.
RUN python3 -m pip install --no-cache-dir fire openai pillow imagehash

COPY annotator /opt/app/annotator
COPY api_sync /opt/app/api_sync
COPY jobs/entrypoint.sh /opt/app/entrypoint.sh

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/opt/app
ENTRYPOINT ["bash", "/opt/app/entrypoint.sh"]
