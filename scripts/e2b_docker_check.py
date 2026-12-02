"""Create ONE short-lived sandbox, check whether Docker can run in it, kill it.

Lease 600 s, on_timeout=kill, so it cannot outlive this check even if the script dies.
Prints only resource facts, never tokens or environment.
"""
import sys
import uuid

sys.path.insert(0, ".")
from annotator.config import load_dotenv  # noqa: E402

load_dotenv(".secrets/e2b.env")
import os  # noqa: E402

from e2b import Sandbox  # noqa: E402

box = Sandbox.create(
    os.environ["E2B_TEMPLATE"],
    timeout=600,
    lifecycle={"on_timeout": "kill", "auto_resume": False},
    metadata={"purpose": "VLA-MT-docker-check", "project": "VLA-MT", "attempt": uuid.uuid4().hex},
    request_timeout=120,
)
print("sandbox:", box.sandbox_id)
try:
    checks = {
        "os": "cat /etc/os-release | head -2",
        "cpu_mem_disk": "nproc; free -g | head -2; df -h / | tail -1",
        "whoami": "whoami; sudo -n true 2>&1 && echo sudo_ok || echo no_sudo",
        "gpu": "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -2",
        "docker_bin": "command -v docker dockerd containerd podman buildah kaniko 2>&1 || true",
        "docker_info": "docker info --format '{{.ServerVersion}} {{.Driver}}' 2>&1 | head -2",
        "cgroup_ns": "cat /proc/1/cgroup | head -2; ls /sys/fs/cgroup | head -5",
        "kernel_caps": "grep CapEff /proc/self/status; ls /dev/fuse 2>&1",
        "net": "curl -s -m 10 -o /dev/null -w 'registry-1.docker.io %{http_code}\\n' https://registry-1.docker.io/v2/; curl -s -m 10 -o /dev/null -w 'pypi %{http_code}\\n' https://pypi.org/simple/",
    }
    for name, cmd in checks.items():
        r = box.commands.run(cmd, timeout=60, request_timeout=90)
        out = (r.stdout + r.stderr).strip().replace("\n", " | ")
        print(f"[{name}] exit={r.exit_code} {out[:300]}")
finally:
    box.kill(request_timeout=30)
    print("killed:", box.sandbox_id)
