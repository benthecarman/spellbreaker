# SPDX-License-Identifier: MIT
"""Runs a spellbreaker command on a rented Vast.ai machine, driven from here.

  spellbreaker remote [--gpu RTX_PRO_6000_WS] [--max-hours 10] [--dry-run] -- harvest MODEL ...

The driver rents the cheapest reliable machine that fits, ships spellbreaker's
committed source, configured prompts TOML, and evaluation prompt files
(downloaded here, so the machine never needs a Hugging Face token), installs
spellbreaker into the vLLM image's own environment, and optionally keeps SSH
reverse tunnels (`--tunnel-port` or `[services].tunnel_ports`) so the remote
machine can reach local proxy/judge services without any key leaving this host.
Every few minutes the run folder is copied back, model weights excepted. If the
machine disappears, another is rented, the copied-back folder is pushed to it,
and the run resumes from its cached steps.
The machine is destroyed, and its destruction confirmed, when the command ends,
fails, hits the hour cap, or the driver is stopped.
"""

import concurrent.futures
import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

IMAGE = "vllm/vllm-openai:v0.36.0"
AVOID_MACHINES = {"44351"}  # throttled to 607 MHz (Oct 20)
SSH_CONTROL_DIR = Path.home() / ".cache" / "spellbreaker" / "ssh"
SSH_CONTROL = ["-o", "ControlMaster=auto", "-o", f"ControlPath={SSH_CONTROL_DIR / 'sb-%C'}", "-o", "ControlPersist=60"]
SSH_OPTIONS = ["-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
               "-o", "ConnectTimeout=15", *SSH_CONTROL]


def ensure_ssh_control_dir() -> Path:
    """Create the private per-user SSH ControlPath directory with 0700 permissions."""
    SSH_CONTROL_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        SSH_CONTROL_DIR.chmod(0o700)
    except OSError:
        pass
    return SSH_CONTROL_DIR
# A run folder without its exports (full copies of the model) or host-only remote telemetry.
RUN_FILTER = ["--exclude", "/exports/*", "--exclude", "/remote_analytics.jsonl"]
# What the final copy leaves out: `download_exports()` brings `release/` itself, with retries.
FINAL_COPY_BACK_FILTER = [
    *RUN_FILTER,
    "--exclude", "/release/*",
    "--exclude", "/decoupled/*",
    "--exclude", "/seed/*",  # the disposable Round-1 model
    "--exclude", "*.partial",
]
# Periodic `copy_back()` syncs reports/plans/logs only, skipping multi-GB checkpoints & partials.
COPY_BACK_FILTER = [
    *FINAL_COPY_BACK_FILTER,
    "--exclude", "*.safetensors",
    "--exclude", "*.gguf",
    "--exclude", "*.bin",
]
# Modal keeps the run on a persistent Volume, so periodic syncs skip multi-GB precompute
# tensors while keeping trained adapters; final syncs still bring `cache/base_anchor_refs.pt`
# and `cache/kl_base.pt` home so trajectory-KL and KL gates stay active locally.
MODAL_PERIODIC_COPY_BACK_FILTER = [
    *COPY_BACK_FILTER,
    "--exclude", "/cache/*.pt",
    "--exclude", "base_zerosft_ipo_refs.pt",
    "--exclude", "*.progress.pt",
]
MODAL_FINAL_COPY_BACK_FILTER = [
    *COPY_BACK_FILTER,
    "--exclude", "/cache/nullspace_*.pt",
    "--exclude", "base_zerosft_ipo_refs.pt",
    "--exclude", "*.progress.pt",
]
# What the image brings and the install must not move.
KEEP_PINNED = r"vllm|torch|torchvision|torchaudio|transformers|tokenizers|triton|xformers|flashinfer[a-z0-9_-]*|humming-kernels|nvidia-cudnn-frontend|nvidia-cutlass-dsl[a-z0-9_-]*|compressed-tensors|xgrammar|numpy|kernels"

_MODEL_VALUE_FLAGS = ("--release", "--train-model", "--seed-model", "--base", "--tokenizer", "--onto")
_NON_HUB_JUDGES = {"local", "api", "skip", "none", ""}


def _is_hub_repo(name: str) -> bool:
    if not name or name.startswith(("-", ".", "/", "~")):
        return False
    if name.startswith("openai:") or name in _NON_HUB_JUDGES:
        return False
    return name.count("/") == 1 and not Path(name).exists()


def _flag_values(command: list[str], flag: str) -> list[str]:
    """Return all values passed to `flag` via either `--flag VAL` or `--flag=VAL`."""
    out: list[str] = []
    prefix = f"{flag}="
    i = 1
    while i < len(command):
        arg = command[i]
        if arg == flag and i + 1 < len(command):
            out.append(command[i + 1])
            i += 2
            continue
        if arg.startswith(prefix):
            out.append(arg[len(prefix):])
        i += 1
    return out


def _positional_args(command: list[str]) -> list[str]:
    """Return leading positional arguments after the subcommand before the first option."""
    if len(command) < 2:
        return []
    end = next((i for i, a in enumerate(command[1:], 1) if a.startswith("-")), len(command))
    return command[1:end]


def extract_command_models(
    command: list[str],
    *,
    local_run_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Extract `(explicit_models, run_json_models)` referenced by a Spellbreaker CLI command.

    Handles `--flag value` and `--flag=value`, `drafting` positional lists + `--draft` JSON,
    Hub `--audn-judge` IDs, and `--run DIR` (`<DIR>/run.json`, falling back to `local_run_dir`).
    Never returns `--hf-repo` upload destinations.
    """
    if not command:
        return [], []
    cmd = command[0]
    explicit: list[str] = []
    pos = _positional_args(command)
    if cmd == "drafting":
        explicit.extend(pos)
        for raw_draft in _flag_values(command, "--draft"):
            try:
                parsed = json.loads(raw_draft)
            except Exception:  # noqa: BLE001
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("model"), str):
                explicit.append(parsed["model"])
    elif pos:
        explicit.append(pos[0])
    for flag in _MODEL_VALUE_FLAGS:
        explicit.extend(_flag_values(command, flag))
    for judge_val in _flag_values(command, "--audn-judge"):
        if _is_hub_repo(judge_val):
            explicit.append(judge_val)

    from_run_json: list[str] = []
    run_vals = _flag_values(command, "--run")
    candidate_jsons: list[Path] = []
    for rv in run_vals:
        p = Path(rv)
        if p.is_dir():
            candidate_jsons.append(p / "run.json")
    if local_run_dir is not None:
        candidate_jsons.append(local_run_dir / "run.json")
    for rj in candidate_jsons:
        if not rj.is_file():
            continue
        try:
            state = json.loads(rj.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(state, dict):
            for key in ("model", "work_model", "tokenizer"):
                val = state.get(key)
                if isinstance(val, str) and val:
                    from_run_json.append(val)
        break

    dedup_explicit: list[str] = []
    for m in explicit:
        if m and m not in dedup_explicit:
            dedup_explicit.append(m)
    dedup_run: list[str] = []
    for m in from_run_json:
        if m and m not in dedup_explicit and m not in dedup_run:
            dedup_run.append(m)
    return dedup_explicit, dedup_run


def pinned_model(spec: str, root: str = "/vol/models") -> tuple[str, str, str]:
    """``REPO@REVISION`` -> (repo, revision, the folder the run names it by): a link to
    that revision's snapshot, so every tool loads exactly it. The folder is the same on
    every provider (Modal's Volume is mounted at /vol), so a run moves between them."""
    repo, sep, revision = spec.partition("@")
    if not sep or repo.count("/") != 1 or not revision:
        raise SystemExit(f"--pin-model wants REPO@REVISION, not {spec!r}")
    return repo, revision, f"{root}/{repo.split('/')[1]}"


# Downloads each pinned revision into a Hub cache and links its folder to the snapshot.
PIN_SCRIPT = ("import json, os, sys\n"
              "os.environ.setdefault('HF_XET_HIGH_PERFORMANCE', '1')\n"
              "from huggingface_hub import snapshot_download\n"
              "for repo in json.loads(sys.argv[1]):\n    print('downloading', repo, flush=True)\n"
              "    snapshot_download(repo, cache_dir=sys.argv[3])\n"
              "for repo, revision, folder in json.loads(sys.argv[2]):\n"
              "    print('downloading', repo, 'at', revision, 'as', folder, flush=True)\n"
              "    path = snapshot_download(repo, revision=revision, cache_dir=sys.argv[3])\n"
              "    os.makedirs(os.path.dirname(folder), exist_ok=True)\n"
              "    if os.path.islink(folder):\n        os.remove(folder)\n"
              "    os.symlink(path, folder)\n"
              "for repo in (json.loads(sys.argv[4]) if len(sys.argv) > 4 else []):\n"
              "    try:\n        print('downloading (best-effort)', repo, flush=True)\n"
              "        snapshot_download(repo, cache_dir=sys.argv[3])\n"
              "    except Exception as exc:\n"
              "        print('warning: best-effort download skipped', repo, exc, flush=True)\n")


def gguf_fraction(qtype: str) -> float:
    """A GGUF's size as a fraction of BF16 weights, from its type's bits (Q4_K_M ~4.5 of 16)."""
    qtype = qtype.upper()
    if qtype in ("BF16", "F16"):
        return 1.0
    if qtype == "F32":
        return 2.0
    digits = re.search(r"(\d+)", qtype.replace("FP4", "4"))
    return (int(digits.group(1)) + 0.5) / 16 if digits else 1.0


# An NVFP4 checkpoint's size as a fraction of BF16: 4.5 bits a weight in the routed experts,
# which are most of a MoE, and the rest as it was.
NVFP4_FRACTION = 0.35


class Driver:
    PROVIDER = "vast"
    outputs_persist = False  # whether the run's folder outlives the machine (Modal's Volume does)
    _periodic_copy_back = False

    def __init__(self, command: list[str], name: str, runs: Path, gpu: str, disk: int | None, max_price: float,
                 max_hours: float, copy_every: int = 300, tunnel_ports: tuple[int, ...] = (),
                 gpus: int = 1, exports_to: Path | None = None,
                 env: tuple[str, ...] = (), image: str = IMAGE, image_run: tuple[str, ...] = (),
                 pin_models: tuple[str, ...] = (),
                 secret_env: tuple[str, ...] = (),
                 optional_tunnel_ports: tuple[int, ...] = ()):
        self.command, self.name, self.gpu, self.disk = command, name, gpu, disk
        # Vast: the image to rent, shell commands that finish it on the machine and Hub
        # revisions downloaded there before the install (Modal builds its own image and
        # keeps pinned models on its Volume, so it passes none of these).
        self.vast_image, self.machine_run = image, tuple(image_run)
        self.machine_pins = [pinned_model(spec) for spec in pin_models]
        self.env = tuple(env)  # extra KEY=VALUE settings for the run, after the defaults
        self.secret_env = tuple(secret_env)  # secret KEY=VALUE settings delivered via 0600 stdin file
        self.optional_tunnel_ports = tuple(optional_tunnel_ports)  # telemetry ports isolated from judge tunnel
        self.waited_s = 0.0  # seconds spent waiting for a provider to have a machine
        self.gpus = gpus
        self.max_price, self.max_hours, self.copy_every, self.tunnel_ports = max_price, max_hours, copy_every, tunnel_ports
        self.local = runs / name
        self.local.mkdir(parents=True, exist_ok=True)
        self.exports_to = exports_to or self.local / "exports"
        self.log_path = self.local / "remote.log"
        self.instance: str | None = None
        self.host = self.port = None
        self.remote_job_failed = False
        self.tunnel_stop = threading.Event()
        self.stop = threading.Event()  # set by SIGINT/SIGTERM; checked at every step
        self.tried: set[str] = set(AVOID_MACHINES)
        self.ssh_options = list(SSH_OPTIONS)  # a provider with its own host keys pins them here

    # -- bookkeeping ---------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %I:%M:%S %p} {message}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def vast(self, *args: str) -> str | None:
        """The CLI's output, or None if the call failed or hung."""
        try:
            result = subprocess.run(["vastai", *args], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return None
        return result.stdout if result.returncode == 0 else None

    def ssh(self, command: str, timeout: int = 600, *, input_text: str | None = None) -> subprocess.CompletedProcess:
        """Never raises: a hung connection comes back as a failed command (return code 124)."""
        ensure_ssh_control_dir()
        argv = ["ssh", "-p", str(self.port), *self.ssh_options, f"root@{self.host}", command]
        try:
            return subprocess.run(argv, input=input_text, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(argv, 124, "", "timed out")

    def rsync(self, source: str, target: str, *extra: str, timeout: int = 3600) -> bool:
        ensure_ssh_control_dir()
        transport = " ".join(["ssh", "-p", str(self.port), *map(shlex.quote, self.ssh_options)])
        try:
            return subprocess.run(["rsync", "-a", "-e", transport, *extra, source, target], capture_output=True,
                                  timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    # -- machines ------------------------------------------------------------
    def plan_disk(self) -> int:
        """GB to rent: the primary model(s) once for cache, plus extra working copies for
        abliteration/harvest/ship/distill, plus any extra models (judges, drafts, --onto),
        GGUF/NVFP4 quants, and slack."""

        pinned = {folder: (repo, revision) for repo, revision, folder in self.machine_pins}

        def size_of(model: str) -> int:
            if Path(model).exists():
                return sum(f.stat().st_size for f in Path(model).rglob("*.safetensors"))
            from huggingface_hub import HfApi

            repo, revision = pinned.get(model.rstrip("/"), (model, None))
            info = HfApi().model_info(repo, revision=revision, files_metadata=True)
            return sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(".safetensors"))

        explicit_models, run_models = extract_command_models(self.command, local_run_dir=self.local)
        pos = _positional_args(self.command)
        onto_models = _flag_values(self.command, "--onto")
        tok_models = set(_flag_values(self.command, "--tokenizer"))
        judge_models = set(_flag_values(self.command, "--audn-judge"))
        run_primary_models: list[str] = []
        run_tok_model: str | None = None
        for rv in (*_flag_values(self.command, "--run"), str(self.local)):
            rj = Path(rv) / "run.json"
            if rj.is_file():
                try:
                    rj_state = json.loads(rj.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError, TypeError):
                    rj_state = {}
                if isinstance(rj_state, dict):
                    for key in ("model", "work_model"):
                        val = rj_state.get(key)
                        if isinstance(val, str) and val and val not in run_primary_models:
                            run_primary_models.append(val)
                    rj_tok = rj_state.get("tokenizer")
                    if isinstance(rj_tok, str) and rj_tok:
                        run_tok_model = rj_tok
                break
        # Only treat a tokenizer entry as non-primary when it differs from `run.json`'s model/work_model.
        if run_tok_model and run_tok_model not in run_primary_models:
            tok_models.add(run_tok_model)
        tok_only_models = tok_models - set(run_primary_models)

        # Pick the primary model by role: leading positional model, else `--base`, else
        # `run.json` (`model` / `work_model`), never a judge or separate tokenizer-only repo.
        primary_candidates: list[str] = []
        if pos:
            primary_candidates.append(pos[0])
        for m in _flag_values(self.command, "--base"):
            if m not in primary_candidates:
                primary_candidates.append(m)
        for m in run_primary_models:
            if m not in primary_candidates:
                primary_candidates.append(m)
        for m in run_models:
            if m not in tok_only_models and m not in primary_candidates:
                primary_candidates.append(m)
        if not primary_candidates:
            for m in explicit_models:
                if m not in tok_only_models and m not in judge_models and m not in primary_candidates:
                    primary_candidates.append(m)

        if not primary_candidates:
            self.log("could not determine model from command; planning 500 GB")
            return 500

        primary_size: int | None = None
        seen_resolved: set[tuple[str, str | None]] = set()
        for pm in primary_candidates:
            key = pinned.get(pm.rstrip("/"), (pm, None))
            try:
                sz = size_of(pm)
            except Exception as error:  # noqa: BLE001 - fall back to 500 GB on primary lookup error
                if pm == primary_candidates[0] and len(primary_candidates) == 1:
                    self.log(f"could not size {pm} ({error}); planning 500 GB")
                    return 500
                continue
            if sz > 0:
                primary_size = sz
                seen_resolved.add(key)
                break

        if primary_size is None:
            self.log(f"could not size primary model {primary_candidates[0]}; planning 500 GB")
            return 500

        cmd = self.command[0] if self.command else ""
        onto_keys = {pinned.get(m.rstrip("/"), (m, None)) for m in onto_models}
        extra_models_size = 0
        for m in explicit_models + run_models:
            key = pinned.get(m.rstrip("/"), (m, None))
            if key in seen_resolved:
                continue
            try:
                sz = size_of(m)
            except Exception:  # noqa: BLE001 - best-effort extra sizing
                continue
            seen_resolved.add(key)
            # Each distinct `--onto` target in `ship` needs both its cache and its merged release.
            mult_m = 2 if (cmd == "ship" and key in onto_keys) else 1
            extra_models_size += sz * mult_m

        copies = 1
        if cmd == "distill":  # one merged export per --mult plus the base checkpoint
            mults_vals = _flag_values(self.command, "--mults")
            mults = len(mults_vals[-1].split(",")) if mults_vals else 1
            copies += mults
        elif cmd == "abliterate":
            copies = 2
        elif cmd == "harvest":
            # Round 1 builds a disposable abliterated seed copy alongside the base model.
            round_vals = _flag_values(self.command, "--round")
            is_r2 = (round_vals and round_vals[-1] == "2") or bool(_flag_values(self.command, "--from-adapter"))
            copies = 1 if is_r2 else 2
        elif cmd == "ship":
            # Merged release copy (additional `--onto` targets already accounted for with mult_m=2).
            copies = 2
        elif cmd == "drafting":
            copies = 1  # every positional model is already summed via extra_models_size

        gguf = 0
        qtypes = _flag_values(self.command, "--gguf")
        if qtypes:
            gguf = primary_size * (1 + sum(map(gguf_fraction, qtypes)) + 1)
        nvfp4 = 0
        if "--nvfp4" in self.command:
            nvfp4 = primary_size * (1 + 2 * NVFP4_FRACTION)
        gb = int((primary_size * copies + extra_models_size + gguf + nvfp4) / 1e9 + 80)
        self.log(
            f"planning {gb} GB of disk: {primary_size / 1e9:.0f} GB of model x {copies}"
            + (f" + {extra_models_size / 1e9:.0f} GB extra models" if extra_models_size else "")
            + (f", {gguf / 1e9:.0f} GB for GGUFs" if qtypes else "")
            + (f", {nvfp4 / 1e9:.0f} GB for NVFP4" if nvfp4 else "")
            + ", plus slack"
        )
        return gb

    def offer(self) -> dict | None:
        # Big models dequantized in RAM need far more CPU memory than a single-GPU job.
        ram = 96 if self.gpus == 1 else 192 * self.gpus
        query = (f"gpu_name={self.gpu} num_gpus={self.gpus} rentable=true verified=true reliability>0.98 "
                 f"disk_space>={self.disk} inet_down>=1500 cuda_vers>=13.2 cpu_ram>={ram}")
        try:
            offers = json.loads(self.vast("search", "offers", query, "-o", "dph_total", "--raw") or "[]")
        except json.JSONDecodeError:
            return None
        return next((o for o in offers if str(o["machine_id"]) not in self.tried and o["dph_total"] <= self.max_price),
                    None)

    def mine(self) -> dict | None:
        """This machine's listing; {} if the listing worked and it is not there (gone);
        None if the listing failed, which is no evidence either way."""
        out = self.vast("show", "instances", "--raw")
        if not out:
            return None
        try:
            return next((i for i in json.loads(out) if str(i["id"]) == str(self.instance)), {})
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def gone(self) -> bool:
        """Gone by two listings a minute apart, so one bad listing cannot make the
        driver rent a second machine while the first keeps billing. A machine whose
        host stopped its container is listed as exited but runs nothing, so it counts
        as gone too."""

        def lost() -> bool:
            info = self.mine()
            return info == {} or (info or {}).get("actual_status") in ("exited", "stopped")

        if not lost():
            return False
        time.sleep(60)
        return lost()

    def destroy(self, why: str) -> None:
        self.tunnel_stop.set()
        if self.instance is None:
            return
        for _ in range(10):  # confirm it is gone: a failed destroy would keep billing
            self.vast("destroy", "instance", str(self.instance), "-y")
            time.sleep(10)
            if self.mine() == {}:  # a failed listing (None) is not a confirmation
                self.log(f"destroyed instance {self.instance} ({why})")
                break
        else:
            self.log(f"INSTANCE {self.instance} NOT CONFIRMED DESTROYED after 10 tries ({why}): "
                     "check `vastai show instances` and destroy it by hand")
        self.instance = None

    def reach(self) -> bool:
        deadline = time.monotonic() + 360  # ~6 minutes wall-clock: some hosts never bring up sshd
        while True:
            if self.stop.is_set():
                return False
            info = self.mine() or {}
            direct = (info.get("ports") or {}).get("22/tcp")
            endpoints = ([(direct[0]["HostPort"], info["public_ipaddr"])] if direct else []) + \
                ([(info["ssh_port"], info["ssh_host"])] if info.get("ssh_host") else [])
            for port, host in endpoints:
                self.port, self.host = port, host
                if self.ssh("true", timeout=30).returncode == 0:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(5)

    def rent(self) -> bool:
        for _ in range(3):
            if self.stop.is_set():
                return False
            offer = self.offer()
            for _ in range(5):  # a failed search, or offers taken a moment ago, can come back
                if offer is not None or self.stop.wait(120):
                    break
                offer = self.offer()
            if offer is None:
                self.log("no suitable offer")
                return False
            self.tried.add(str(offer["machine_id"]))
            created = self.vast("create", "instance", str(offer["id"]), "--image", self.vast_image, "--disk", str(self.disk),
                                "--ssh", "--direct", "--label", f"spellbreaker-{self.name}", "--raw")
            try:
                self.instance = str(json.loads(created or "")["new_contract"])
            except (json.JSONDecodeError, KeyError, TypeError):
                self.log(f"could not rent offer {offer['id']}")
                continue
            self.hourly_rate: float | None = None
            if offer.get("dph_total") is not None:
                try:
                    self.hourly_rate = float(offer["dph_total"])
                except (TypeError, ValueError):
                    self.hourly_rate = None
            self.log(f"rented offer {offer['id']} (${offer['dph_total']:.2f}/h, {offer.get('geolocation')}) "
                     f"as instance {self.instance}")
            boot_deadline = time.monotonic() + 20 * 60  # up to 20 minutes wall-clock to boot
            while time.monotonic() < boot_deadline:
                if (self.mine() or {}).get("actual_status") == "running" or self.stop.is_set():
                    break
                time.sleep(5)
            if self.reach():
                self.log(f"running at {self.host}:{self.port}")
                return True
            self.destroy("unreachable over SSH, trying another host")
        return False

    # -- the job -------------------------------------------------------------
    def _kill_tunnel_proc(self) -> None:
        for attr in ("_tunnel_proc", "_opt_tunnel_proc"):
            proc = getattr(self, attr, None)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def _install_signal_handlers(self) -> None:
        def _on_signal(_signum, _frame) -> None:
            self.stop.set()
            self.tunnel_stop.set()
            self._kill_tunnel_proc()
            proc = getattr(self, "_active_proc", None)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

    def tunnel(self) -> None:
        """Reverse tunnels for the judge ports (and optional telemetry ports in a separate
        SSH process so a telemetry port conflict never breaks judge tunnels)."""
        self.tunnel_stop.set()  # end an earlier machine's tunnel, if any
        self._kill_tunnel_proc()
        if not self.tunnel_ports and not self.optional_tunnel_ports:
            return
        stop = self.tunnel_stop = threading.Event()
        host, port = self.host, self.port  # this machine's, even after a re-rent moves self's
        options = [
            "-o", "ControlMaster=no", "-o", "ControlPath=none",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
            "-o", "TCPKeepAlive=yes",
            *self.ssh_options,
        ]
        if self.tunnel_ports:
            forwards = [a for p in self.tunnel_ports for a in ("-R", f"{p}:127.0.0.1:{p}")]

            def keep() -> None:
                while not stop.is_set():
                    proc = subprocess.Popen(
                        ["ssh", "-N", "-p", str(port), *options, "-o", "ExitOnForwardFailure=yes",
                         *forwards, f"root@{host}"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                    )
                    self._tunnel_proc = proc
                    _, err = proc.communicate()
                    if not stop.is_set():
                        msg = (err or "").strip().splitlines()
                        if msg:
                            self.log(f"ssh tunnel dropped ({msg[-1]}); reconnecting")
                        stop.wait(5)

            threading.Thread(target=keep, daemon=True).start()

        opt_ports = tuple(p for p in self.optional_tunnel_ports if p not in self.tunnel_ports)
        if opt_ports:
            opt_forwards = [a for p in opt_ports for a in ("-R", f"{p}:127.0.0.1:{p}")]

            def keep_opt() -> None:
                while not stop.is_set():
                    proc = subprocess.Popen(
                        ["ssh", "-N", "-p", str(port), *options, "-o", "ExitOnForwardFailure=no",
                         *opt_forwards, f"root@{host}"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
                    )
                    self._opt_tunnel_proc = proc
                    proc.wait()
                    if not stop.is_set():
                        stop.wait(10)

            threading.Thread(target=keep_opt, daemon=True).start()
        if not self.tunnel_ports:
            return
        # Wait briefly for reverse port forwards to bind before starting the remote job.
        probe = " && ".join(
            f"(ss -tln 2>/dev/null || netstat -tln 2>/dev/null) | grep -q ':{p} '"
            for p in self.tunnel_ports
        )
        deadline = time.monotonic() + 15.0
        while not stop.is_set() and time.monotonic() < deadline:
            if self.ssh(probe, timeout=10).returncode == 0:
                return
            time.sleep(0.5)

    def bundle(self) -> Path:
        """spellbreaker's committed source and the prompt files, ready to ship."""
        from ..evals import prompts

        work = Path(tempfile.mkdtemp(prefix="spellbreaker-remote-"))
        repo = Path(__file__).resolve().parents[3]
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "src", "pyproject.toml"],
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            self.log("warning: uncommitted changes in spellbreaker are not shipped (only HEAD is)")
        subprocess.run(f"git -C {shlex.quote(str(repo))} archive --format=tar --prefix=spellbreaker/ HEAD "
                       f"| tar -x -C {shlex.quote(str(work))}", shell=True, check=True)
        # `git archive HEAD` leaves gitlink (submodule) directories empty; archive
        # each initialized submodule committed in HEAD alongside spellbreaker/.
        submods = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "HEAD"],
                                 capture_output=True, text=True, check=True).stdout.splitlines()
        for line in submods:
            if not line.startswith("160000 "):
                continue
            sub_path = line.split("\t", 1)[1]
            # Only bundle the `abliterix` submodule when actually running `abliterate`.
            if sub_path == "abliterix" and (not self.command or self.command[0] != "abliterate"):
                continue
            sub_dir = repo / sub_path
            if (sub_dir / ".git").exists():
                subprocess.run(
                    f"git -C {shlex.quote(str(sub_dir))} archive --format=tar "
                    f"--prefix={shlex.quote(f'spellbreaker/{sub_path}/')} HEAD "
                    f"| tar -x -C {shlex.quote(str(work))}",
                    shell=True,
                    check=True,
                )
        data = work / "data"
        data.mkdir()
        from huggingface_hub import hf_hub_download
        from .. import config

        cfg_path = config.configured_path()
        if cfg_path is not None and cfg_path.is_file():
            (data / config.FILENAME).write_bytes(cfg_path.read_bytes())
            from ..evals import private as private_evals

            try:
                bundled_priv = private_evals.bundle_into_data_dir(data)
                if bundled_priv:
                    self.log(f"bundled {len(bundled_priv)} private eval asset(s) into SPELLBREAKER_DATA")
            except Exception as exc:
                self.log(f"note: skipping private eval bundle ({type(exc).__name__}: {exc})")

        try:
            eval_text_files = prompts.text_files()
        except config.ConfigError:
            eval_text_files = []
            self.log("note: [datasets.eval] not configured; skipping private eval dataset download")
        for repo, revision, remote in eval_text_files:
            path = hf_hub_download(repo, remote, repo_type="dataset", revision=revision)
            (data / prompts.local_name(remote)).write_bytes(Path(path).read_bytes())
        # Ship any requested image set plus the configured private vision split (if any).
        named = [self.command[self.command.index("--image-set") + 1]] if "--image-set" in self.command else []
        try:
            has_sv = prompts.sensitive_vision_spec() is not None
        except config.ConfigError:
            has_sv = False
        extra_img = ["sensitive-vision"] if has_sv else []
        for name in dict.fromkeys(named + extra_img):
            spec = prompts.image_set_spec(name)
            for remote, local in prompts.image_files(spec).values():
                path = hf_hub_download(spec["repo"], remote, repo_type="dataset", revision=spec["revision"])
                (data / local).write_bytes(Path(path).read_bytes())
        return work

    def setup(self, work: Path) -> bool:
        return self.ship(work) and self.prepare_machine() and self.install()

    def prepare_machine(self) -> bool:
        """The --image-run commands, then the --pin-model downloads, on the machine. Run
        detached and polled: a download of hundreds of GB outlives any one connection."""
        if not self.machine_run and not self.machine_pins:
            return True
        steps = [f"({command})" for command in self.machine_run]
        if self.machine_pins:
            self.log("downloading " + ", ".join(f"{r}@{v} (as {f})" for r, v, f in self.machine_pins))
            steps.append(f"python3 -c {shlex.quote(PIN_SCRIPT)} '[]' {shlex.quote(json.dumps(self.machine_pins))} "
                         "/workspace/hf/hub")
        job = ("cd /workspace && rm -f out/PREPARED out/PREPARE_FAILED && (" + " && ".join(steps)
               + ") > out/prepare.log 2>&1 && touch out/PREPARED || touch out/PREPARE_FAILED")
        self.ssh(f"setsid nohup bash -c {shlex.quote(job)} > /dev/null 2>&1 < /dev/null &", timeout=60)
        last_gone_check = time.monotonic()
        while not self.stop.wait(5):
            marker_res = self.ssh("ls /workspace/out", timeout=150)
            tokens = set((marker_res.stdout or "").split())
            if "PREPARED" in tokens:
                self.log("machine prepared")
                return True
            now = time.monotonic()
            check_gone = marker_res.returncode != 0 or (now - last_gone_check >= 30)
            if check_gone:
                last_gone_check = now
            if "PREPARE_FAILED" in tokens or (check_gone and self.gone()):
                self.rsync(f"root@{self.host}:/workspace/out/prepare.log", str(self.local / "prepare.log"))
                self.log("machine preparation failed; see prepare.log")
                return False
        return False

    def push_cached_steps(self) -> None:
        """Resuming on a new machine: the run's cached steps, as last copied back."""
        if any((self.local / step).exists() for step in (
            "run.json", "base", "cache", "r1", "r2", "kl_base.pt", "search", "corpus", "evals",
        )):
            self.rsync(f"{self.local}/", f"root@{self.host}:/workspace/runs/{self.name}/", *RUN_FILTER,
                       "--exclude", "remote.log")

    def ship(self, work: Path) -> bool:
        """spellbreaker's source, the prompt files and any earlier run state, onto the machine."""
        self.ssh("mkdir -p /workspace/out /workspace/runs && (command -v rsync >/dev/null || "
                 "(apt-get update -qq && apt-get install -y -qq rsync >/dev/null))", timeout=900)
        if not (self.rsync(f"{work}/spellbreaker/", f"root@{self.host}:/workspace/spellbreaker/", "--delete")
                and self.rsync(f"{work}/data/", f"root@{self.host}:/workspace/data/")):
            return False
        self.push_cached_steps()
        return True

    def install(self) -> bool:
        # Install into the image's environment without touching its vLLM, torch or Transformers.
        extras, modules = ["mmlu"], ""
        if "--nvfp4" in self.command:
            extras, modules = extras + ["nvfp4"], modules + ", modelopt"
        if "--harmbench" in self.command:
            extras, modules = extras + ["harmbench"], modules + ", spacy"
        extras = ",".join(extras)
        # The pins as NAME==VERSION, which pip takes as constraints even for a package the
        # image installed from a git commit or a wheel URL (pip freeze lists those as URLs).
        keep = ("import importlib.metadata as m, re; "
                "print('\\n'.join(sorted({f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions() "
                "if re.fullmatch(KEEP, d.metadata['Name'] or '', re.I)})))").replace("KEEP", repr(KEEP_PINNED))
        pip_args = f"-q -c /tmp/keep.txt -e '/workspace/spellbreaker[{extras}]'"
        install = (f"cd /workspace && python3 -c {shlex.quote(keep)} > /tmp/keep.txt "
                   f"&& (command -v uv >/dev/null && uv pip install --system {pip_args} "
                   f"|| python3 -m pip install {pip_args}) > /workspace/out/setup.log 2>&1 "
                   f"&& python3 -c 'import spellbreaker, vllm, torch{modules}"
                   + ("; assert torch.cuda.is_available()" if self.gpus else "") + "' "
                   ">> /workspace/out/setup.log 2>&1")
        if "--gguf" in self.command:  # build llama.cpp now, so a failed build costs no search
            install += (" && (command -v uv >/dev/null && uv pip install --system -q cmake "
                        "|| python3 -m pip install -q cmake) >> /workspace/out/setup.log 2>&1 && python3 -c "
                        "'from spellbreaker.quant import llamacpp; llamacpp.ensure()' >> /workspace/out/setup.log 2>&1")
        if self.command and self.command[0] == "abliterate":
            ax_deps = "optuna peft pydantic-settings questionary rich openai psutil"
            install += (
                f" && (command -v uv >/dev/null && uv pip install --system -q -c /tmp/keep.txt {ax_deps}"
                f" && uv pip install --system -q --no-deps -e /workspace/spellbreaker/abliterix"
                f" || (python3 -m pip install -q -c /tmp/keep.txt {ax_deps}"
                f" && python3 -m pip install -q --no-deps -e /workspace/spellbreaker/abliterix))"
                " >> /workspace/out/setup.log 2>&1"
                " && python3 -c 'import abliterix, optuna, peft' >> /workspace/out/setup.log 2>&1"
            )
        for attempt in range(3):  # a host's network can drop mid-install
            result = self.ssh(install, timeout=3600)
            if result.returncode == 0 or self.stop.is_set():
                break
            self.log(f"install attempt {attempt + 1} failed; retrying on this machine")
            time.sleep(30)
        if result.returncode != 0:
            self.log("setup failed; see /workspace/out/setup.log on the machine")
            self.rsync(f"root@{self.host}:/workspace/out/setup.log", str(self.local / "setup.log"))
        return result.returncode == 0

    def start(self) -> None:
        command = list(self.command)
        if "--backend" not in command and command[0] in ("evals", "distill"):
            command += ["--backend", "vllm"]
        if command[0] in ("evals", "distill", "drafting"):
            command += ["--runs", "/workspace/runs", "--name", self.name]
        if self.gpus > 1 and "--gpus" not in command and command[0] not in ("train", "ship", "merge", "decouple"):
            command += ["--gpus", str(self.gpus)]
        secret_prefix = ""
        if self.secret_env:
            secret_lines = "\n".join(
                f"export {shlex.quote(e)}" for e in self.secret_env
            ) + "\n"
            sec_res = self.ssh(
                "mkdir -p /workspace/out && umask 077 && cat > /workspace/out/.env.secret",
                timeout=30,
                input_text=secret_lines,
            )
            if sec_res.returncode != 0:
                self.log(f"warning: failed to write remote secret env file (rc={sec_res.returncode})")
            secret_prefix = (
                "if [ -f /workspace/out/.env.secret ]; then "
                ". /workspace/out/.env.secret; rm -f /workspace/out/.env.secret; fi; "
            )
        job = (
            secret_prefix
            + "export SPELLBREAKER_DATA=/workspace/data HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            + "".join(" " + shlex.quote(e) for e in self.env)
            + "; cd /workspace && rm -f out/DONE out/FAILED; "
            f"(spellbreaker {' '.join(shlex.quote(c) for c in command)} > out/run.log 2>&1 "
            "&& touch out/DONE || touch out/FAILED)"
        )
        self.ssh(f"setsid nohup bash -c {shlex.quote(job)} > /dev/null 2>&1 < /dev/null &", timeout=60)
        self.log("started: spellbreaker " + " ".join(command))

    def _rsync_stream(self, source: str, target: str, *extra: str, timeout: int = 3600) -> bool:
        """One bulk rsync over its own non-multiplexed SSH TCP connection so parallel
        shard workers saturate the link instead of sharing a single ControlMaster socket."""
        if "rsync" in self.__dict__ or type(self).rsync is not Driver.rsync:
            return self.rsync(source, target, *extra, timeout=timeout)
        opts = ["-o", "ControlMaster=no", "-o", "ControlPath=none", *self.ssh_options]
        transport = " ".join(["ssh", "-p", str(self.port), *map(shlex.quote, opts)])
        try:
            return subprocess.run(["rsync", "-a", "-e", transport, *extra, source, target], capture_output=True,
                                  timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def _rsync_exports(self, remote_exports: str, local_exports: Path, workers: int = 6) -> bool:
        """Copy `remote_exports/` into `local_exports/`, deduplicating hardlinked large shards
        (>= 64 MiB) by remote `(dev, ino)` so each unique inode is transferred once (fanned out
        across parallel rsync workers when there are >= 2 unique shards) and duplicate paths are
        hardlinked locally. Finishes with a single `rsync -a` (without `-H`) so small metadata
        files like `README.md` stay independent copies. If listing or any shard worker fails,
        logs a warning and falls through to the authoritative single-stream rsync."""
        listing = self.ssh(f"find {shlex.quote(remote_exports)} -type f -size +64M -printf '%D\\t%i\\t%s\\t%P\\n'",
                           timeout=150)
        by_inode: dict[tuple[str, str], tuple[int, list[str]]] = {}
        if listing.returncode != 0:
            self.log(f"parallel export listing failed (rc={listing.returncode}); falling back to single-stream rsync")
        elif listing.stdout:
            for line in listing.stdout.splitlines():
                parts = line.split("\t", 3)
                if len(parts) == 4 and parts[2].isdigit() and parts[3]:
                    dev_s, ino_s, size_s, rel = parts
                    inode_key = (dev_s, ino_s)
                    size = int(size_s)
                elif len(parts) == 2 and parts[0].isdigit() and parts[1]:
                    size_s, rel = parts
                    inode_key = ("path", rel)
                    size = int(size_s)
                else:
                    continue
                entry = by_inode.get(inode_key)
                if entry is None:
                    by_inode[inode_key] = (size, [rel])
                else:
                    entry[1].append(rel)
        groups = sorted(by_inode.values(), key=lambda item: -item[0])  # largest unique shards first (LPT)
        has_dups = any(len(rels) > 1 for _, rels in groups)
        if len(groups) >= 2 or has_dups:
            for _, rels in groups:
                (local_exports / rels[0]).parent.mkdir(parents=True, exist_ok=True)
            n_workers = min(workers, len(groups))
            dup_count = sum(len(rels) - 1 for _, rels in groups)
            dup_note = f" (deduplicating {dup_count} hardlinks)" if dup_count else ""
            self.log(f"downloading {len(groups)} large export files{dup_note} with {n_workers} parallel rsync workers")

            def fetch(rel: str) -> bool:
                return self._rsync_stream(f"root@{self.host}:{remote_exports}/{rel}", str(local_exports / rel),
                                          "--partial", timeout=6 * 3600)

            canonicals = [rels[0] for _, rels in groups]
            if len(canonicals) >= 2:
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                    results = list(pool.map(fetch, canonicals))
            else:
                results = [fetch(canonicals[0])]
            for ok, (_, rels) in zip(results, groups):
                if not ok or len(rels) <= 1:
                    continue
                canonical_local = local_exports / rels[0]
                if not canonical_local.exists():
                    continue
                canon_st = os.stat(canonical_local)
                for dup in rels[1:]:
                    dup_local = local_exports / dup
                    dup_local.parent.mkdir(parents=True, exist_ok=True)
                    if dup_local.exists() or dup_local.is_symlink():
                        try:
                            dup_st = os.stat(dup_local)
                            if (dup_st.st_dev, dup_st.st_ino) == (canon_st.st_dev, canon_st.st_ino):
                                continue
                        except OSError:
                            pass
                        dup_local.unlink(missing_ok=True)
                    try:
                        os.link(canonical_local, dup_local)
                    except OSError:
                        pass
            if not all(results):
                failed = sum(not ok for ok in results)
                self.log(f"warning: {failed} of {len(groups)} parallel export transfers failed; "
                         "falling back to single-stream rsync")
        return self.rsync(f"root@{self.host}:{remote_exports}/", f"{local_exports}/", "--partial", timeout=6 * 3600)

    def _model_dirs(self) -> list[tuple[str, Path]] | None:
        """The run's folders of finished models on the machine, and where each goes here:
        `exports/`, and the `release/` that `ship` writes. None if the machine can't say."""
        root = f"/workspace/runs/{self.name}"
        found = self.ssh(f"cd {shlex.quote(root)} 2>/dev/null || exit 0; "
                         "for d in exports release; do [ -d $d ] && echo $d; done; true", timeout=150)
        if found.returncode != 0:
            return None
        # `--exports-to` names a volume with room for models, so a release goes there too, under
        # the run's name: runs can share that folder, and two releases must not mix.
        release_to = (self.local / "release" if self.exports_to == self.local / "exports"
                      else self.exports_to / f"{self.name}-release")
        to = {"exports": self.exports_to, "release": release_to}
        return [(f"{root}/{d}", to[d]) for d in (found.stdout or "").split() if d in to]

    def _download_model_dirs(self, lost: str) -> bool:
        """Copy every model folder here; a dropped transfer resumes where it stopped.
        `lost` says in the log what becomes of a folder that could not be copied."""
        for attempt in range(5):
            dirs = self._model_dirs()
            if dirs is not None:
                break
            self.log(f"listing the run's models failed (attempt {attempt + 1})")
            time.sleep(10)
        else:
            self.log(f"EXPORTS NOT DOWNLOADED: {lost}")
            return False
        complete = True
        for remote_dir, local_dir in dirs:
            what = remote_dir.rsplit("/", 1)[1]
            local_dir.mkdir(parents=True, exist_ok=True)
            self.log(f"downloading the {what} to {local_dir}")
            for attempt in range(5):
                if self._rsync_exports(remote_dir, local_dir):
                    self.log(f"{what} downloaded")
                    break
                self.log(f"{what} download attempt {attempt + 1} failed")
            else:
                self.log(f"{what.upper()} NOT DOWNLOADED: {lost}")
                complete = False
        return complete

    def download_exports(self) -> bool:
        """The run's models -- the winners' exports, their replays and quants, and a shipped
        release -- copied here before the machine goes; the other copies leave them out."""
        return self._download_model_dirs("lost with the machine")

    def copy_back(self) -> bool:
        """Everything but the models. The last copy also brings any other weights the run
        wrote, and is retried: what it misses is lost with the machine."""
        source, target = f"root@{self.host}:/workspace/runs/{self.name}/", f"{self.local}/"
        copied = False
        if self._periodic_copy_back:
            filt = MODAL_PERIODIC_COPY_BACK_FILTER if self.outputs_persist else COPY_BACK_FILTER
            copied = self.rsync(source, target, *filt)
        elif self.outputs_persist:
            for attempt in range(3):
                if self.rsync(source, target, *MODAL_FINAL_COPY_BACK_FILTER):
                    copied = True
                    break
                self.log(f"final copy of the run attempt {attempt + 1} failed")
            else:
                self.log("RUN NOT FULLY COPIED: run files remain on the persistent Volume")
        else:
            for attempt in range(3):
                if self.rsync(source, target, *FINAL_COPY_BACK_FILTER):
                    copied = True
                    break
                self.log(f"final copy of the run attempt {attempt + 1} failed")
            else:
                self.log("RUN NOT FULLY COPIED: the rest is lost with the machine")
        self.rsync(f"root@{self.host}:/workspace/out/run.log", str(self.local / "run.log"))
        return copied

    def _remote_hourly_rate(self) -> float | None:
        return float(self.hourly_rate) if getattr(self, "hourly_rate", None) else None

    def _remote_analytics_file(self) -> Path:
        return self.local / "remote_analytics.jsonl"

    def finish_run(self, why: str) -> bool:
        """Copy back run outputs & exports and terminate the compute machine."""
        from .. import timing as _timing

        rate = self._remote_hourly_rate()
        t0 = time.monotonic()
        ok_copy = self.copy_back()
        _timing.record_remote_phase(
            self.PROVIDER, "copy_back", time.monotonic() - t0,
            gpu_billed=bool(self.gpus > 0), hourly_rate=rate,
            detail=self.name, succeeded=ok_copy,
            analytics_file=self._remote_analytics_file(),
        )
        t1 = time.monotonic()
        ok_exp = self.download_exports()
        _timing.record_remote_phase(
            self.PROVIDER, "download_exports", time.monotonic() - t1,
            gpu_billed=bool(self.gpus > 0), hourly_rate=rate,
            detail=self.name, succeeded=ok_exp,
            analytics_file=self._remote_analytics_file(),
        )
        self.destroy(why)
        return ok_copy and ok_exp

    def run(self, dry_run: bool = False) -> int:
        self.disk = self.disk or self.plan_disk()
        if dry_run:
            offer = self.offer()
            print(json.dumps({"offer": offer and {k: offer.get(k) for k in ("id", "machine_id", "gpu_name", "dph_total",
                                                                              "geolocation", "disk_space")},
                              "image": self.vast_image, "image_run": self.machine_run,
                              "pinned_models": self.machine_pins, "command": self.command, "local_run": str(self.local), "disk": self.disk,
                              "gpus": self.gpus,
                              "max_hours": self.max_hours, "tunnel_ports": self.tunnel_ports}, indent=1))
            return 0
        from .. import timing as _timing

        start = time.time()
        stop = self.stop
        self._install_signal_handlers()
        work = self.bundle()
        max_attempts = 1 + int(getattr(self, "max_retries", 2))
        try:
            for attempt in range(max_attempts):  # optionally replace a preempted machine and resume
                _timing.emit_paseo_progress(detail=f"remote ({self.name}): renting {self.gpus}x {self.gpu}")
                _t_rent0 = time.monotonic()
                if stop.is_set() or not self.rent():
                    _timing.record_remote_phase(
                        self.PROVIDER, "rent", time.monotonic() - _t_rent0,
                        gpu_billed=False, detail=self.name, succeeded=False,
                        analytics_file=self._remote_analytics_file(),
                    )
                    return 1
                _rate = self._remote_hourly_rate()
                _timing.record_remote_phase(
                    self.PROVIDER, "rent", time.monotonic() - _t_rent0,
                    gpu_billed=False, detail=self.name,
                    analytics_file=self._remote_analytics_file(),
                )
                _timing.emit_paseo_progress(detail=f"remote ({self.name}): provisioning sandbox")
                _t_setup0 = time.monotonic()
                if not self.setup(work):
                    _timing.record_remote_phase(
                        self.PROVIDER, "setup", time.monotonic() - _t_setup0,
                        gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                        detail=self.name, succeeded=False,
                        analytics_file=self._remote_analytics_file(),
                    )
                    self.destroy("setup failed")
                    if stop.is_set():
                        return 1
                    continue
                _timing.record_remote_phase(
                    self.PROVIDER, "setup", time.monotonic() - _t_setup0,
                    gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                    detail=self.name, analytics_file=self._remote_analytics_file(),
                )
                if stop.is_set():
                    self.destroy("stopped")
                    return 1
                self.tunnel()
                self.start()
                _t_cmd0 = time.monotonic()
                _cmd_recorded = False
                _cmd_ok = False
                _timing.emit_paseo_progress(
                    detail=f"remote ({self.name}): running spellbreaker {self.command[0]}",
                    metrics={"gpu": f"{self.gpus}x {self.gpu}"},
                )
                poll_every = min(15, self.copy_every)
                last_copy = time.monotonic()
                try:
                    while not stop.wait(poll_every):
                        # Longer than ssh's keepalive (3 x 30 s), so a network blip is a failed check, not an end.
                        marker_res = self.ssh("ls /workspace/out", timeout=150)
                        marker_tokens = set((marker_res.stdout or "").split())
                        if "DONE" in marker_tokens or "FAILED" in marker_tokens:
                            _timing.emit_paseo_progress(detail=f"remote ({self.name}): syncing final outputs & exports")
                            ok = "DONE" in marker_tokens
                            _cmd_ok = ok
                            _cmd_recorded = True
                            _timing.record_remote_phase(
                                self.PROVIDER, "gpu_command", time.monotonic() - _t_cmd0,
                                gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                                detail=str(self.command[0]) if self.command else self.name,
                                succeeded=ok, analytics_file=self._remote_analytics_file(),
                            )
                            self.remote_job_failed = not ok
                            copied_ok = self.finish_run("done" if ok else "failed")
                            return 0 if (ok and copied_ok) else 1
                        now = time.monotonic()
                        did_copy = False
                        if now - last_copy >= self.copy_every:
                            self._periodic_copy_back = True
                            try:
                                self.copy_back()
                            finally:
                                self._periodic_copy_back = False
                            last_copy = time.monotonic()
                            did_copy = True
                        # Time spent waiting for a machine to start bills nothing and is not the run's.
                        if time.time() - start - self.waited_s > self.max_hours * 3600:
                            _cmd_recorded = True
                            _timing.record_remote_phase(
                                self.PROVIDER, "gpu_command", time.monotonic() - _t_cmd0,
                                gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                                detail=f"{self.command[0]} (max_hours)" if self.command else "max_hours",
                                succeeded=False, analytics_file=self._remote_analytics_file(),
                            )
                            self.finish_run(f"hit the {self.max_hours}-hour cap")
                            return 1
                        if (marker_res.returncode != 0 or did_copy) and self.gone():
                            _cmd_recorded = True
                            _timing.record_remote_phase(
                                self.PROVIDER, "gpu_command", time.monotonic() - _t_cmd0,
                                gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                                detail=f"{self.command[0]} (preempted)" if self.command else "preempted",
                                succeeded=False, analytics_file=self._remote_analytics_file(),
                            )
                            if attempt + 1 < max_attempts:
                                self.log("the machine disappeared or stopped; renting another to resume")
                                self.destroy("gone")  # a stopped machine is still listed, and bills for its disk
                                break
                            self.log("the machine disappeared or stopped; not re-renting (max_retries=0)")
                            self.destroy("gone")
                            return 1
                    else:
                        _cmd_recorded = True
                        _timing.record_remote_phase(
                            self.PROVIDER, "gpu_command", time.monotonic() - _t_cmd0,
                            gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                            detail=f"{self.command[0]} (stopped)" if self.command else "stopped",
                            succeeded=False, analytics_file=self._remote_analytics_file(),
                        )
                        # On Modal, outputs already persist on /vol; terminate immediately on stop
                        # rather than blocking in slow copy_back/sync while the user is cancelling.
                        if getattr(self, "sandbox", None) is None:
                            self.copy_back()
                            self.download_exports()
                        self.destroy("stopped")
                        return 1
                finally:
                    if not _cmd_recorded:
                        _timing.record_remote_phase(
                            self.PROVIDER, "gpu_command", time.monotonic() - _t_cmd0,
                            gpu_billed=bool(self.gpus > 0), hourly_rate=_rate,
                            detail=f"{self.command[0]} (stopped)" if self.command else "stopped",
                            succeeded=_cmd_ok, analytics_file=self._remote_analytics_file(),
                        )
            return 1
        finally:
            import shutil

            if self.instance is not None or getattr(self, "sandbox", None) is not None:
                self.destroy("driver exiting")
            if work != self.local and work.name.startswith("spellbreaker-remote-"):
                shutil.rmtree(work, ignore_errors=True)
            self.log("run ended")
