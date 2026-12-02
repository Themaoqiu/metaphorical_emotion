"""Build the VLA-MT job image inside a self-managed E2B sandbox and smoke-test it.

- creates one sandbox (lease 3 h, on_timeout=kill), tagged project=VLA-MT
- uploads the build context (annotator/, api_sync/, jobs/) as a tarball
- runs `docker build` in the background, polls build.exit, streams the log tail
- smoke-tests imports inside the built image (no GPU here, so no model load)
- records the base-image digest, then kills the sandbox

Pushing to ECR is NOT done here: it needs AWS credentials that do not exist yet.
Prints no tokens or environment.
"""
import io
import sys
import tarfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, ".")
from annotator.config import load_dotenv  # noqa: E402

load_dotenv(".secrets/e2b.env")
import os  # noqa: E402

from e2b import Sandbox  # noqa: E402

IMAGE = "vla-mt:dev"
WORK = "/home/user/vla-mt"


def context_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("annotator", "api_sync", "jobs"):
            tar.add(name, arcname=name, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return buf.getvalue()


def run(box, cmd, timeout=120):
    r = box.commands.run(cmd, timeout=timeout, request_timeout=timeout + 30)
    return r.exit_code, (r.stdout + r.stderr).strip()


payload = context_tarball()
print(f"context tarball: {len(payload) / 1e6:.2f} MB")
box = Sandbox.create(
    os.environ["E2B_TEMPLATE"],
    timeout=3 * 3600,
    lifecycle={"on_timeout": "kill", "auto_resume": False},
    metadata={"purpose": "VLA-MT-image-build", "project": "VLA-MT", "attempt": uuid.uuid4().hex},
    request_timeout=120,
)
print("sandbox:", box.sandbox_id, flush=True)
try:
    run(box, f"mkdir -p {WORK}")
    box.files.write(f"{WORK}/ctx.tgz", payload)
    code, out = run(box, f"cd {WORK} && tar xzf ctx.tgz && rm ctx.tgz && ls && df -h / | tail -1")
    print(out, flush=True)

    box.commands.run(
        f"bash -lc 'cd {WORK} && docker build -f jobs/Dockerfile -t {IMAGE} . > build.log 2>&1; "
        f"echo $? > build.exit'",
        background=True, timeout=0,
    )
    t0 = time.time()
    while True:
        time.sleep(45)
        code, out = run(box, f"cat {WORK}/build.exit 2>/dev/null; tail -n 2 {WORK}/build.log | cut -c1-160")
        lines = out.splitlines()
        elapsed = int(time.time() - t0)
        if lines and lines[0].strip().isdigit():
            status = int(lines[0])
            print(f"[{elapsed}s] build finished, exit={status}", flush=True)
            break
        print(f"[{elapsed}s] " + (lines[-1] if lines else "(no output)"), flush=True)
        if elapsed > 2.5 * 3600:
            print("build timed out", flush=True)
            status = -1
            break

    code, tail = run(box, f"tail -n 25 {WORK}/build.log")
    print("---- build.log tail ----\n" + tail, flush=True)

    if status == 0:
        checks = {
            "size": f"docker image inspect {IMAGE} --format '{{{{.Size}}}}' | awk '{{printf \"%.1f GB\\n\", $1/1e9}}'",
            "base_digest": "docker image inspect vllm/vllm-openai:latest --format '{{index .RepoDigests 0}}'",
            "imports": f"docker run --rm --entrypoint python {IMAGE} -c "
                       "\"import annotator.cli, annotator.layers.layer2_read, annotator.layers.layer4_trace, "
                       "annotator.backends.vllm_backend, api_sync.api; import vllm, torch; "
                       "print('annotator ok | vllm', vllm.__version__, '| torch', torch.__version__)\"",
            "entrypoint_guard": f"docker run --rm {IMAGE} 2>&1 | tail -2",
        }
        for name, cmd in checks.items():
            code, out = run(box, cmd, timeout=600)
            print(f"[{name}] exit={code} {out[-400:]}", flush=True)
finally:
    box.kill(request_timeout=30)
    print("killed:", box.sandbox_id, flush=True)
