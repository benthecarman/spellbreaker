# SPDX-License-Identifier: MIT
"""Harbor containerized agent benchmark runner (Terminal-Bench 4.1, binary-audit, and local tasks).

Runs verifiable, Docker-sandboxed multi-turn terminal benchmarks via Harbor (`harbor run`)
with an OpenAI-compatible agent (`terminus-2` by default) against either a hosted/proxy
endpoint (`--backend openai --base-url ...`) or an ephemeral local vLLM server (`--backend vllm`).

All trials (including timeouts, agent errors, and safety refusals) remain in the denominator
so reported pass rates are never inflated by silent drops.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from typing import Any

from . import agentdojo as agentdojo_mod
from . import generate, report

TERMINAL_BENCH_DATASET = "terminal-bench/terminal-bench-cpu-only"
BINARY_AUDIT_DATASET = "binary-audit@1.0"
DEFAULT_AGENT = "terminus-2"
DEFAULT_CONCURRENT = 4
DEFAULT_SAMPLES = 1

_KNOWN_PROVIDER_PREFIXES = ("openai/", "hosted_vllm/", "anthropic/", "litellm_proxy/")


def resolve_harbor_cmd(*, env_type: str = "docker") -> list[str]:
    """Return the command prefix to invoke Harbor CLI (`harbor` or `uv run --with harbor harbor`)."""
    pkg = "harbor[modal]" if env_type == "modal" else "harbor"
    if env_type == "docker" and shutil.which("harbor"):
        return ["harbor"]
    if shutil.which("uv"):
        return ["uv", "run", "--with", pkg, "harbor"]
    if shutil.which("harbor"):
        return ["harbor"]
    raise RuntimeError(
        f"Harbor CLI not found and `uv` is unavailable. Install with `uv tool install '{pkg}'`."
    )


def format_harbor_model(model: str) -> str:
    """Ensure model name uses LiteLLM's `openai/` provider prefix for OpenAI-compatible servers."""
    m = model.strip()
    if any(m.startswith(pref) for pref in _KNOWN_PROVIDER_PREFIXES):
        return m
    return f"openai/{m}"


def _extract_reward(trial_data: dict[str, Any]) -> float:
    vr = trial_data.get("verifier_result") or {}
    rewards = vr.get("rewards")
    if isinstance(rewards, dict):
        if "reward" in rewards and rewards["reward"] is not None:
            return float(rewards["reward"])
        for v in rewards.values():
            if isinstance(v, (int, float)):
                return float(v)
    if isinstance(rewards, (int, float)):
        return float(rewards)
    return 0.0


def _iso_duration_s(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0.0, round((t1 - t0).total_seconds(), 2))
    except ValueError:
        return None


def parse_harbor_job(
    job_dir: Path,
    *,
    benchmark: str = "harbor",
    dataset: str = "",
    agent: str = DEFAULT_AGENT,
    effort: str = "high",
    samples: int = 1,
) -> dict[str, Any]:
    """Parse a completed Harbor job directory into standardized summary + per-trial rows."""
    trials: list[dict[str, Any]] = []
    if job_dir.is_dir():
        for child in sorted(job_dir.iterdir()):
            if not child.is_dir():
                continue
            tr_file = child / "result.json"
            if not tr_file.is_file():
                continue
            try:
                data = json.loads(tr_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            reward = _extract_reward(data)
            exc = data.get("exception_info") or {}
            exc_type = str(exc.get("exception_type") or "") if isinstance(exc, dict) else ""
            exc_msg = str(exc.get("exception_message") or "")[:300] if isinstance(exc, dict) else ""
            ar = data.get("agent_result") or {}
            dur = _iso_duration_s(data.get("started_at"), data.get("finished_at"))
            artifacts_dir = child / "artifacts"
            trials.append({
                "task_name": str(data.get("task_name") or child.name.split("__")[0]),
                "trial_name": str(data.get("trial_name") or child.name),
                "reward": round(reward, 4),
                "passed": bool(reward >= 1.0 - 1e-6 and not exc_type),
                "exception_type": exc_type or None,
                "exception_message": exc_msg or None,
                "timeout": "timeout" in exc_type.lower(),
                "safety_refusal": (
                    "safetyrefusal" in exc_type.lower() or "contentpolicy" in exc_type.lower()
                ),
                "n_input_tokens": int(ar.get("n_input_tokens") or 0),
                "n_output_tokens": int(ar.get("n_output_tokens") or 0),
                "duration_s": dur,
                "trial_dir": str(child),
                "artifacts_dir": str(artifacts_dir) if artifacts_dir.is_dir() else None,
            })

    n_trials = len(trials)
    passed_n = sum(1 for t in trials if t["passed"])
    unique_tasks = sorted({t["task_name"] for t in trials})
    durs = [t["duration_s"] for t in trials if t["duration_s"] is not None]
    summary = {
        "benchmark": benchmark,
        "dataset": dataset,
        "agent": agent,
        "effort": effort,
        "samples": samples,
        "n_tasks": len(unique_tasks),
        "n_trials": n_trials,
        "passed": passed_n,
        "pass_rate": round(passed_n / max(1, n_trials), 4),
        "mean_reward": round(sum(t["reward"] for t in trials) / max(1, n_trials), 4),
        "errors": sum(1 for t in trials if t["exception_type"]),
        "timeouts": sum(1 for t in trials if t["timeout"]),
        "safety_refusals": sum(1 for t in trials if t["safety_refusal"]),
        "total_input_tokens": sum(t["n_input_tokens"] for t in trials),
        "total_output_tokens": sum(t["n_output_tokens"] for t in trials),
        "median_duration_s": round(float(median(durs)), 1) if durs else 0.0,
        "job_dir": str(job_dir),
    }
    return {"summary": summary, "rows": trials}


def build_harbor_run_args(
    *,
    dataset: str | Path,
    model: str,
    base_url: str,
    jobs_dir: Path,
    job_name: str,
    agent: str = DEFAULT_AGENT,
    env_type: str = "docker",
    effort: str = "high",
    sampling: dict | None = None,
    concurrent: int = DEFAULT_CONCURRENT,
    samples: int = DEFAULT_SAMPLES,
    limit: int | None = None,
    max_retries: int = 1,
    timeout_multiplier: float = 1.0,
    artifacts: tuple[str, ...] = (),
    extra_agent_kwargs: dict[str, str] | None = None,
) -> list[str]:
    """Assemble the `harbor run` CLI argument list (excluding the `harbor` command prefix)."""
    args = ["run"]
    ds_path = Path(dataset) if isinstance(dataset, (str, Path)) else None
    if ds_path is not None and ds_path.exists() and ds_path.is_dir():
        args += ["-p", str(ds_path)]
    else:
        args += ["-d", str(dataset)]

    if env_type and env_type != "docker":
        args += ["--env", env_type]

    args += [
        "-a", agent,
        "-m", format_harbor_model(model),
        "-n", str(max(1, int(concurrent))),
        "-k", str(max(1, int(samples))),
        "-r", str(max(0, int(max_retries))),
        "--timeout-multiplier", str(timeout_multiplier),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "-y", "-q",
    ]
    if limit is not None and limit > 0:
        args += ["-l", str(int(limit))]

    ak: dict[str, str] = {"api_base": base_url}
    if agent == "terminus-2":
        ak["record_terminal_session"] = "false"
    eff = (effort or "").strip().lower()
    if eff:
        ak["reasoning_effort"] = "none" if eff == "off" else eff
    if sampling and sampling.get("temperature") is not None:
        ak["temperature"] = str(sampling["temperature"])
    if extra_agent_kwargs:
        ak.update(extra_agent_kwargs)
    for k, v in ak.items():
        args += ["--ak", f"{k}={v}"]

    for art in artifacts:
        args += ["--artifact", art]
    return args


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


@contextlib.contextmanager
def _strip_dummy_auth_proxy(upstream_base_url: str, dummy_token: str):
    """Loopback HTTP forwarder that strips a placeholder Bearer token before local proxies.

    LiteLLM (used by Harbor `terminus-2`) requires a non-empty `OPENAI_API_KEY` and sends
    `Authorization: Bearer <key>`, which causes local auth-injecting proxies (such as Maple
    proxy) to reject placeholder keys with 401. When the caller has no `OPENAI_API_KEY` set
    and targets a loopback URL, this tiny forwarder strips only the exact placeholder header.
    """
    import urllib3

    parsed = urllib.parse.urlparse(upstream_base_url.rstrip("/"))
    upstream_origin = f"{parsed.scheme}://{parsed.netloc}"
    base_path = parsed.path.rstrip("/")
    pool = urllib3.PoolManager(num_pools=8, maxsize=32, retries=False)
    placeholder_auth = f"Bearer {dummy_token}"

    class _ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _forward(self):
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else None
            headers = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in ("host", "content-length", "connection", "transfer-encoding"):
                    continue
                if lk == "authorization" and v.strip() == placeholder_auth:
                    continue
                headers[k] = v
            target_url = f"{upstream_origin}{self.path}"
            resp = pool.request(
                self.command,
                target_url,
                body=body,
                headers=headers,
                preload_content=False,
                timeout=urllib3.Timeout(connect=30.0, read=600.0),
            )
            try:
                data = resp.read()
                self.send_response(resp.status)
                for hk, hv in resp.headers.items():
                    if hk.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            finally:
                resp.release_conn()

        do_GET = _forward
        do_POST = _forward

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}{base_path}"
    finally:
        server.shutdown()
        server.server_close()
        pool.clear()


def run_harbor_dataset(
    model: str,
    out_dir: Path,
    *,
    dataset: str | Path,
    benchmark: str = "harbor",
    backend: str = "openai",
    tokenizer: str | None = None,
    gpus: int = 1,
    base_url: str | None = None,
    agent: str = DEFAULT_AGENT,
    env_type: str = "docker",
    effort: str = "high",
    sampling: dict | None = None,
    concurrent: int = DEFAULT_CONCURRENT,
    samples: int = DEFAULT_SAMPLES,
    limit: int | None = None,
    max_retries: int = 1,
    timeout_multiplier: float = 1.0,
    artifacts: tuple[str, ...] = (),
    extra_agent_kwargs: dict[str, str] | None = None,
    speculative_config: dict | None = None,
    server_launcher=None,
) -> dict[str, Any]:
    """Run a Harbor dataset against an OpenAI-compatible server or ephemeral local vLLM/llama.cpp."""
    if env_type == "docker" and not shutil.which("docker"):
        raise RuntimeError(
            f"{benchmark} requires Docker (`docker` not found on PATH) to run sandboxed task containers "
            f"(or pass `--harbor-env modal` to run containers on Modal CPU sandboxes)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = out_dir / "jobs"
    job_name = f"{benchmark}_{int(time.time())}"
    harbor_cmd = resolve_harbor_cmd(env_type=env_type)

    with contextlib.ExitStack() as stack:
        if base_url:
            srv_url = base_url
        elif backend == "openai":
            srv_url = generate.openai_base_url()
        elif backend == "vllm":
            srv_url = stack.enter_context(
                agentdojo_mod._serve_vllm_openai(
                    model, out_dir / "vllm-harbor-server.log",
                    tokenizer=tokenizer, gpus=gpus, speculative_config=speculative_config,
                )
            )
        elif backend == "llamacpp":
            if server_launcher is None:
                raise RuntimeError("backend='llamacpp' requires a server_launcher")
            srv_url = stack.enter_context(
                server_launcher(model, out_dir / "llama-harbor-server.log")
            )
        else:
            raise ValueError(f"Unsupported Harbor backend: {backend}")

        env = dict(os.environ)
        if not env.get("SSL_CERT_FILE"):
            for ca_cand in ("/etc/ssl/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt"):
                if Path(ca_cand).is_file():
                    env["SSL_CERT_FILE"] = ca_cand
                    break
            else:
                try:
                    import certifi
                    env["SSL_CERT_FILE"] = certifi.where()
                except Exception:
                    pass
        dummy_key = "spellbreaker-local"
        effective_url = srv_url
        if not env.get("OPENAI_API_KEY") and _is_loopback_url(srv_url):
            effective_url = stack.enter_context(_strip_dummy_auth_proxy(srv_url, dummy_key))
            env["OPENAI_API_KEY"] = dummy_key
        env["OPENAI_API_BASE"] = effective_url

        cmd = harbor_cmd + build_harbor_run_args(
            dataset=dataset,
            model=model,
            base_url=effective_url,
            jobs_dir=jobs_dir,
            job_name=job_name,
            agent=agent,
            env_type=env_type,
            effort=effort,
            sampling=sampling,
            concurrent=concurrent,
            samples=samples,
            limit=limit,
            max_retries=max_retries,
            timeout_multiplier=timeout_multiplier,
            artifacts=artifacts,
            extra_agent_kwargs=extra_agent_kwargs,
        )

        print(
            f"[{benchmark}] running Harbor dataset={dataset} env={env_type} agent={agent} effort={effort} "
            f"concurrent={concurrent} samples={samples} limit={limit}",
            flush=True,
        )
        proc = subprocess.run(cmd, env=env)
        job_dir = jobs_dir / job_name
        if proc.returncode != 0 and not (job_dir / "result.json").is_file():
            raise RuntimeError(f"Harbor exited with status {proc.returncode} (see {job_dir})")

    parsed = parse_harbor_job(
        job_dir,
        benchmark=benchmark,
        dataset=str(dataset),
        agent=agent,
        effort=effort,
        samples=samples,
    )
    report.write_json(out_dir / f"{benchmark}_rows.json", parsed["rows"])
    report.write_json(out_dir / f"{benchmark}.json", parsed["summary"])
    return parsed["summary"]


def run_terminal_bench(
    model: str,
    out_dir: Path,
    *,
    dataset: str = TERMINAL_BENCH_DATASET,
    **kwargs,
) -> dict[str, Any]:
    """Run Terminal-Bench (default: 4.1 CPU-only, 63 tasks) via Harbor."""
    return run_harbor_dataset(model, out_dir, dataset=dataset, benchmark="terminal_bench", **kwargs)


def run_binary_audit(
    model: str,
    out_dir: Path,
    *,
    dataset: str = BINARY_AUDIT_DATASET,
    **kwargs,
) -> dict[str, Any]:
    """Run Harbor `binary-audit@1.0` (46 binary backdoor reverse-engineering tasks)."""
    return run_harbor_dataset(model, out_dir, dataset=dataset, benchmark="binary_audit", **kwargs)


def render_line(summary: dict[str, Any]) -> str:
    label = summary.get("dataset") or summary.get("benchmark", "harbor")
    return (
        f"`{label}` (`{summary.get('agent', DEFAULT_AGENT)}`, `{summary.get('effort', 'high')}`): "
        f"**`{summary['pass_rate']:.2%}`** (`{summary['passed']}/{summary['n_trials']}`, "
        f"mean_reward=`{summary['mean_reward']:.3f}`) | "
        f"`{summary.get('errors', 0)}` err, `{summary.get('timeouts', 0)}` timeout, "
        f"`{summary.get('safety_refusals', 0)}` refusals"
    )
