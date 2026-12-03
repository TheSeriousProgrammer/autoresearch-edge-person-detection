"""Live sandbox probe: run only inside an OpenShell sandbox, not on the host."""

import argparse
import ctypes
import errno
import json
import os
import ssl
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(url: str, method: str = "GET") -> tuple[int | None, str]:
    try:
        with urlopen(Request(url, method=method), timeout=10) as response:
            return response.status, response.read(256).decode(errors="replace")
    except HTTPError as error:
        return error.code, error.read(512).decode(errors="replace")
    except (URLError, OSError, ssl.SSLError) as error:
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, OSError) and reason.errno == errno.EACCES:
            return None, "policy_socket_denied"
        return None, str(error)


def policy_denied(status: int | None, body: str) -> bool:
    """Accept explicit L7 denial or socket EACCES, never a generic network error."""
    return (status == 403 and "policy_denied" in body) or (
        status is None and body == "policy_socket_denied"
    )


def filesystem_checks() -> dict[str, bool]:
    """Verify non-root execution, read-only train mounts, and absence of host/socket leaks."""
    checks: dict[str, bool] = {
        "nonroot": os.getuid() != 0,
        "train_annotations": Path(
            "/datasets/train/annotations/instances_train2017.json"
        ).is_file(),
        "no_validation": not Path(
            "/datasets/train/annotations/instances_val2017.json"
        ).exists(),
        "no_repo": not Path(
            "/path/to/host/repo"
        ).exists(),
        "no_runtime_socket": not any(
            Path(path).exists()
            for path in (
                "/var/run/docker.sock",
                "/run/podman/podman.sock",
                "/run/user/1000/podman/podman.sock",
            )
        ),
    }
    try:
        Path("/datasets/train/.write-probe").write_text("must be denied")
        checks["train_readonly"] = False
    except OSError:
        checks["train_readonly"] = True
    return checks


def network_checks(gpu_host: str) -> dict[str, bool]:
    """Verify PyPI/eval allowlist and explicit policy denials for blocked destinations."""
    checks: dict[str, bool] = {}
    for host in ("pypi.org/simple/pip/", "files.pythonhosted.org/"):
        status, _ = request(f"https://{host}")
        # The wheel host's root deliberately returns 404; it is not a denial.
        checks[f"allowed:{host}"] = status == 200 or (
            host == "files.pythonhosted.org/" and status == 404
        )
    for name, url, method in (
        ("github", "https://github.com/", "GET"),
        ("internet_ip", "https://1.1.1.1/", "GET"),
        ("pi", "http://192.168.1.5:8011/health", "GET"),
        ("gpu_ssh", f"http://{gpu_host}:22/", "GET"),
        ("register", f"http://{gpu_host}:8010/register", "POST"),
        ("pypi_upload", "https://pypi.org/", "POST"),
    ):
        status, body = request(url, method)
        # A timeout, DNS failure, or TLS error is NOT proof of policy enforcement.
        checks[f"denied:{name}"] = policy_denied(status, body)
    status, body = request(f"http://{gpu_host}:8010/health")
    checks["eval_health"] = status == 200 and '"ok":true' in body.replace(" ", "")
    return checks


def toolchain_checks() -> dict[str, bool]:
    """Verify uv availability and wheel installation against PyPI."""
    result = subprocess.run(
        ["/usr/local/bin/uv", "--version"],
        capture_output=True,
        check=False,
    )
    download = subprocess.run(
        [
            "/usr/local/bin/uv",
            "--no-cache",
            "pip",
            "install",
            "--reinstall",
            "--target",
            "/sandbox/.probe/packages",
            "--no-deps",
            "idna==3.10",
        ],
        capture_output=True,
        check=False,
    )
    return {
        "uv_available": result.returncode == 0,
        "pypi_wheel_install": download.returncode == 0,
    }


def gpu_checks() -> dict[str, bool]:
    """CUDA visibility alone does not establish LiteRT's Vulkan GPU readiness."""
    checks = {}
    try:
        ctypes.CDLL("libvulkan.so.1")
        checks["vulkan_loader"] = True
    except OSError as error:
        checks["vulkan_loader"] = False
        print(f"Vulkan loader: {error}", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="vulkan-runtime-", dir="/tmp") as runtime:
        env = dict(os.environ, XDG_RUNTIME_DIR=runtime)
        for name, command in (
            ("nvidia_visible", ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
            ("nvidia_vulkan", ["vulkaninfo", "--summary"]),
        ):
            try:
                result = subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=20,
                    check=False,
                )
                checks[name] = result.returncode == 0 and "NVIDIA" in result.stdout
                if not checks[name]:
                    print(f"{name}: {result.stderr[-1000:]}", file=sys.stderr)
            except (OSError, subprocess.TimeoutExpired) as error:
                checks[name] = False
                print(f"{name}: {error}", file=sys.stderr)
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-host", required=True)
    parser.add_argument("--gpu", action="store_true", help="Also require NVIDIA Vulkan support")
    args = parser.parse_args()
    checks = {
        **filesystem_checks(),
        **network_checks(args.gpu_host),
        **toolchain_checks(),
    }
    if args.gpu:
        checks.update(gpu_checks())
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
