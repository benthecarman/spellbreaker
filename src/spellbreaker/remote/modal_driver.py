# SPDX-License-Identifier: MIT
"""Runs a spellbreaker command in a Modal Sandbox, driven from here.

  spellbreaker remote --provider modal --gpu B200 --gpus 8 -- harvest MODEL ...

The same contract as the Vast driver (vast.py), which this one reuses for
shipping the source, installing, optional SSH tunnels, the periodic copies and
the hour cap. What Modal changes:

- The machine is a Sandbox running sshd. Modal containers take no SSH by
  default, so the Sandbox exposes port 22 as a raw TCP tunnel and the driver
  logs in with a key made for this run; the Sandbox's host key is made here
  too and pinned, so nothing else can answer as the machine. Configured reverse
  tunnels (`--tunnel-port` / `[services].tunnel_ports`) then work as on Vast,
  and no key leaves this host.
- The run folder and the Hugging Face cache live on a Modal Volume
  (spellbreaker-NAME by default), mounted at /vol. A preempted or expired
  Sandbox loses nothing written to it: the next Sandbox mounts the same
  Volume and the run resumes from its cached steps.
- Before any GPU starts, a CPU Sandbox downloads the models the command names
  into the Volume, so no GPU time goes on downloads.
- The exports and a shipped release are downloaded from a CPU Sandbox after
  the GPU Sandbox is terminated: they are on the Volume, so the GPUs need not
  wait for the transfer, and a lost GPU Sandbox does not lose them
  (--fetch-exports gets them later).
- A Sandbox lives at most 24 hours (Modal's limit). Its timeout is the hour
  cap plus half an hour, so a Sandbox stops billing even if this server dies.
  A longer run continues in a new Sandbox.

This server must stay on for the whole run: it holds the judge.
"""

import inspect
import json
import re
import shlex
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

from .vast import (
    IMAGE,
    KEEP_PINNED,
    MODAL_FINAL_COPY_BACK_FILTER,
    PIN_SCRIPT,
    SSH_CONTROL,
    Driver,
    _is_hub_repo,
    extract_command_models,
    pinned_model,
)

APP = "spellbreaker"
MOUNT = "/vol"
MAX_SANDBOX_HOURS = 24  # Modal's limit for a Sandbox's timeout
# Waiting out a GPU shortage: the pause between requests, and for how long to keep asking.
# Modal holds each request ~20 min before saying no, so the pause is short.
CAPACITY_RETRY_MINUTES, CAPACITY_RETRY_HOURS = 1, 6
HELPER_CPU, HELPER_MEMORY_GB = 8.0, 8  # helper Sandboxes: 8 vCPU for fast hf_xet and parallel rsync
# Modal's list prices per GPU-hour (modal.com/pricing, Dec 22, 2026), for the dry run's estimate.
# CPU and memory are billed on top, by request or use, whichever is higher.
GPU_PRICES = {"B300": 8.99, "B200": 7.49, "B200+": 7.49, "H200": 4.99, "H100": 4.29, "H100!": 4.29,
              "RTX-PRO-6000": 3.39, "A100-80GB": 2.50, "L40S": 1.95}

_FALLBACK_STATIC_DEPS = (
    "accelerate>=1.10",
    "compressed-tensors>=0.15.0",
    "datasets>=4.0",
    "editables>=0.3",
    "hatchling",
    "huggingface-hub>=1.33",
    "lm-eval[hf,api]==0.4.13",
    "modal>=1.6.3",
    "pillow>=13.0.0",
    "pyarrow>=21",
    "sentencepiece>=0.1.98,<0.3.0",
    "tiktoken>=0.9",
    "xgrammar>=0.1.18",
    "tomli-w>=1.0",
)


def _dep_name(spec: str) -> str:
    return re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _helper_hf_hub_specs() -> list[str]:
    """Read huggingface-hub requirement specs from pyproject.toml so
    helper_image() stays pinned consistently with the repository."""
    repo = Path(__file__).resolve().parents[3]
    specs: list[str] = []
    toml_path = repo / "pyproject.toml"
    if toml_path.exists():
        for dep in tomllib.loads(toml_path.read_text()).get("project", {}).get("dependencies", []):
            if _dep_name(dep) == "huggingface-hub" and dep not in specs:
                specs.append(dep)
    return specs or ["huggingface-hub>=1.33"]


def _needs_bfcl(command: list[str]) -> bool:
    """Whether `command` uses `bfcl-eval` (single-turn BFCL, multi-turn BFCL, or harvest anchors)."""
    if "--bfcl" in command or "--bfcl-mt" in command:
        return True
    if not command:
        return False
    if command[0] in ("baseline", "harvest"):
        return True
    if command[0] in ("eval", "screen", "qualify") and "--no-bfcl" not in command:
        return True
    return False


def _static_image_dep_layers(command: list[str]) -> list[list[str]]:
    """Split static third-party Python dependencies into a fixed core layer plus
    command-specific optional extra layers so Modal caches the core layer across all commands."""
    pinned_re = re.compile(KEEP_PINNED, re.I)
    repo = Path(__file__).resolve().parents[3]
    toml_path = repo / "pyproject.toml"
    raw_layers: list[list[str]] = []
    if toml_path.exists():
        proj = tomllib.loads(toml_path.read_text()).get("project", {})
        opt = proj.get("optional-dependencies", {})
        raw_layers.append([*proj.get("dependencies", []), *opt.get("mmlu", []), "hatchling", "editables>=0.3"])
        is_qual_cmd = bool(command) and command[0] in ("baseline", "eval")
        if "--harmbench" in command or is_qual_cmd:
            raw_layers.append(list(opt.get("harmbench", [])))
        if "--agentdojo" in command or is_qual_cmd:
            raw_layers.append(list(opt.get("agentdojo", [])))
        if "--nvfp4" in command:
            raw_layers.append(list(opt.get("nvfp4", [])))
        if command and (
            command[0] == "abliterate"
            or (command[0] == "harvest" and "--abliterate-backend" in command and "abliterix" in command)
        ):
            raw_layers.append([
                "optuna>=4.5,<6.0",
                "peft~=0.18",
                "pydantic-settings~=2.10",
                "questionary~=2.1",
                "rich>=14.1,<16.0",
                "openai>=2,<3",
                "psutil~=7.1",
                "uv-build>=0.8.11,<0.14.0",
            ])
    else:
        raw_layers.append(list(_FALLBACK_STATIC_DEPS))
        if "--harmbench" in command:
            raw_layers.append(["spacy>=3.8,<3.9"])
        if "--nvfp4" in command:
            raw_layers.append(["nvidia-modelopt==0.47.0"])
    layers: list[list[str]] = []
    seen_specs: set[str] = set()
    for raw in raw_layers:
        kept: list[str] = []
        for spec in raw:
            name = _dep_name(spec)
            if not name or name == "spellbreaker" or pinned_re.fullmatch(name) or spec in seen_specs:
                continue
            seen_specs.add(spec)
            kept.append(spec)
        if kept:
            layers.append(sorted(kept))
    return layers


def _static_image_deps(command: list[str]) -> list[str]:
    """Static third-party Python dependencies pre-installed into the cached Modal image
    layer so GPU startup only installs spellbreaker with `--no-deps`."""
    return sorted(spec for layer in _static_image_dep_layers(command) for spec in layer)

# The Sandbox's entry point: install the run's keys, write the container's environment
# where sshd hands it to logins (an SSH session would otherwise lose the image's PATH and
# Modal's GPU variables), put the run folders on the Volume and serve SSH.
BOOT = r"""
set -e
mkdir -p /run/sshd /root/.ssh /root/.cache /workspace/out "$VOL/runs" "$VOL/hf" "$VOL/tmp" \
  "$VOL/cache/vllm" "$VOL/cache/flashinfer" "$VOL/cache/triton" "$VOL/cache/torch_extensions" \
  "$VOL/cache/tilelang" "$VOL/cache/deepgemm" "$VOL/cache/inductor"
printf '%s\n' "$SPELLBREAKER_AUTHORIZED_KEY" > /root/.ssh/authorized_keys
printf '%s\n' "$SPELLBREAKER_HOST_KEY" > /etc/ssh/spellbreaker_host_key
chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys /etc/ssh/spellbreaker_host_key
ln -sfn "$VOL/runs" /workspace/runs
ln -sfn "$VOL/cache/vllm" /root/.cache/vllm
ln -sfn "$VOL/cache/flashinfer" /root/.cache/flashinfer
ln -sfn "$VOL/cache/triton" /root/.triton
ln -sfn "$VOL/cache/torch_extensions" /root/.cache/torch_extensions
ln -sfn "$VOL/cache/tilelang" /root/.cache/tilelang
ln -sfn "$VOL/cache/tilelang" /root/.tilelang
python3 - <<'PY'
import os
skip = {"SPELLBREAKER_AUTHORIZED_KEY", "SPELLBREAKER_HOST_KEY", "HOSTNAME", "PWD", "SHLVL", "_"}
lines = []
for k, v in sorted(os.environ.items()):
    if k in skip or "\n" in v or "\r" in v:
        continue
    lines.append(f"{k}={v}\n")
with open("/root/.ssh/environment", "w", encoding="utf-8") as fh:
    fh.writelines(lines)
PY
cat <<EOF >> /root/.ssh/environment
HF_HOME=$VOL/hf
VLLM_CACHE_ROOT=$VOL/cache/vllm
FLASHINFER_WORKSPACE_BASE=$VOL/cache/flashinfer
TRITON_CACHE_DIR=$VOL/cache/triton
TILELANG_CACHE_DIR=$VOL/cache/tilelang
DG_JIT_CACHE_DIR=$VOL/cache/deepgemm
TORCHINDUCTOR_CACHE_DIR=$VOL/cache/inductor
SPELLBREAKER_VLLM_PREFETCH=1
VLLM_ALLREDUCE_USE_FLASHINFER=0
VLLM_ALLREDUCE_USE_SYMM_MEM=0
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm
VLLM_ENABLE_GEMM_RS=0
VLLM_ENGINE_READY_TIMEOUT_S=3600
EOF
exec /usr/sbin/sshd -D -e -o HostKey=/etc/ssh/spellbreaker_host_key -o PermitRootLogin=prohibit-password \
  -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitUserEnvironment=yes \
  -o AllowTcpForwarding=yes -o ClientAliveInterval=10 -o ClientAliveCountMax=2
"""


def keypair(folder: Path, name: str) -> tuple[str, str]:
    """A new ed25519 key pair in `folder`: (private key text, public key line)."""
    path = folder / name
    path.unlink(missing_ok=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"spellbreaker-{name}", "-f", str(path)],
                   check=True)
    return path.read_text(), path.with_suffix(".pub").read_text().strip()


def hub_models(
    command: list[str],
    *,
    local_run_dir: Path | None = None,
    include_run_json: bool = True,
) -> list[str]:
    """The Hugging Face repos the command loads, for the CPU Sandbox to download first:
    the model and every release it replays onto or makes quants from. Local folders and
    trials of earlier runs are not on the Hub and are left out."""
    explicit, from_run = extract_command_models(command, local_run_dir=local_run_dir)
    names = explicit + (from_run if include_run_json else [])
    models: list[str] = []
    for name in names:
        if _is_hub_repo(name) and name not in models:
            models.append(name)
    return models


def _baseline_decouple_model_arg(command: list[str]) -> str | None:
    """Return the positional model argument for `baseline MODEL ...` when decoupling is enabled."""
    if not command or command[0] != "baseline":
        return None
    if "--no-decouple" in command:
        return None
    for i, arg in enumerate(command[1:], 1):
        if arg == "--backend" and i + 1 < len(command) and command[i + 1] == "openai":
            return None
        if arg == "--backend=openai":
            return None
    # First non-flag positional token after `baseline`.
    i = 1
    while i < len(command):
        arg = command[i]
        if arg in ("--run", "--profile", "--split", "--gpus", "--backend", "--base-url",
                   "--audn-judge", "--tokenizer", "--kl-backend", "--ticket", "-c", "--config"):
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        return arg
    return None


def _baseline_decouple_run_dir(command: list[str], default_run_dir: str) -> str:
    """Resolve the remote `--run` directory for `baseline MODEL ...` (defaulting to `default_run_dir`)."""
    for i, arg in enumerate(command[1:], 1):
        if arg == "--run" and i + 1 < len(command):
            return command[i + 1]
        if arg.startswith("--run="):
            return arg.split("=", 1)[1]
    return default_run_dir


_PREPARE_DECOUPLE_SCRIPT = r"""
import json, sys
from pathlib import Path

model_arg, dst_dir = sys.argv[1], Path(sys.argv[2])
src_dir = Path(model_arg)
if not src_dir.is_dir():
    # `cmd_baseline` only decouples local directories (e.g. pinned `/vol/models/...`);
    # unpinned Hub IDs stay untouched by `run_state.should_decouple`.
    print(f"[prepare/decouple] skip: {model_arg!r} is not a local checkpoint directory", flush=True)
    sys.exit(0)

from spellbreaker import safetensors_io

if safetensors_io.find_index_file(src_dir) is None:
    print(f"[prepare/decouple] skip: {src_dir} is not a sharded safetensors dir", flush=True)
    sys.exit(0)
if len(list(src_dir.glob("*.safetensors"))) < 4:
    print(f"[prepare/decouple] skip: {src_dir} has < 4 shards", flush=True)
    sys.exit(0)

sig_file = dst_dir / ".decouple_source.json"
if safetensors_io.is_complete_checkpoint_dir(dst_dir) and sig_file.is_file():
    try:
        if json.loads(sig_file.read_text(encoding="utf-8")).get("src_fp") == safetensors_io.path_fingerprint(src_dir):
            print(f"[prepare/decouple] already decoupled and verified: {dst_dir}", flush=True)
            sys.exit(0)
    except Exception:
        pass

info = safetensors_io.decouple_attention_shards(src_dir, dst_dir)
print(
    f"[prepare/decouple] decoupled {src_dir} -> {dst_dir} "
    f"(attn_keys={info['attn_keys']}, {info['elapsed_s']:.1f}s)",
    flush=True,
)
"""


def _split_hub_models(
    command: list[str],
    *,
    local_run_dir: Path | None = None,
    pinned_repos: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return `(required_hub_models, best_effort_run_json_models)` excluding pinned repos."""
    pinned_repos = pinned_repos or set()
    explicit, from_run = extract_command_models(command, local_run_dir=local_run_dir)
    req: list[str] = []
    for name in explicit:
        if _is_hub_repo(name) and name not in pinned_repos and name not in req:
            req.append(name)
    best: list[str] = []
    for name in from_run:
        if _is_hub_repo(name) and name not in pinned_repos and name not in req and name not in best:
            best.append(name)
    return req, best


class ModalDriver(Driver):
    PROVIDER = "modal"
    outputs_persist = True

    def __init__(self, command: list[str], name: str, runs: Path, gpu: str | None, max_hours: float,
                 gpus: int = 1, exports_to: Path | None = None, tunnel_ports: tuple[int, ...] = (),
                 copy_every: int = 300, volume: str | None = None, image: str = IMAGE,
                 image_pip: tuple[str, ...] = (), image_run: tuple[str, ...] = (), cpu: float | None = None,
                 memory_gb: int | None = None, prepare: bool = True,
                 env: tuple[str, ...] = (), pin_models: tuple[str, ...] = (),
                 modal_secrets: tuple[str, ...] = (),
                 fetch_exports_on_finish: bool = True,
                 max_retries: int | None = None,
                 secret_env: tuple[str, ...] = (),
                 optional_tunnel_ports: tuple[int, ...] = ()):
        super().__init__(command, name, runs, gpu or "B200", disk=0, max_price=0, max_hours=max_hours,
                         copy_every=copy_every, tunnel_ports=tunnel_ports, gpus=gpus, exports_to=exports_to,
                         env=env, secret_env=secret_env, optional_tunnel_ports=optional_tunnel_ports)
        self.volume_name = volume or f"spellbreaker-{name}"
        self.image_ref, self.image_pip, self.image_run = image, tuple(image_pip), tuple(image_run)
        # Requests, billed whether used or not; a container may use more if its host has it.
        # CPU-only jobs (`--gpus 0`, e.g. `inspect` loading fp32 lm_head or `ship` merges)
        # default to 8 vCPU / 32 GiB so they don't OOM at 8 GiB.
        self.cpu = cpu if cpu is not None else (4.0 * gpus if gpus else 8.0)
        self.memory_gb = memory_gb if memory_gb is not None else (32 * gpus if gpus else 32)
        self.prepare_models = prepare
        self.pins = [pinned_model(spec, f"{MOUNT}/models") for spec in pin_models]
        self.modal_secrets = tuple(modal_secrets)
        self.fetch_exports_on_finish = fetch_exports_on_finish and ("--hf-repo" not in command)
        # Avoid unexpectedly auto-renting a second GPU Sandbox after manual termination
        # (especially when `--overwrite` is present); default to 0 retries unless opted in.
        self.max_retries = 0 if max_retries is None else max(0, int(max_retries))
        self.sandbox = None
        self.no_capacity = False  # the last Sandbox did not start for want of GPUs
        self.keys: Path | None = None  # this run's SSH keys, kept out of the run folder (it goes to the Volume)
        self._app = self._volume = self._image = self._helper_image = None

    # -- Modal objects, made on first use ------------------------------------
    def app(self):
        import modal

        if self._app is None:
            self._app = modal.App.lookup(APP, create_if_missing=True)
        return self._app

    def volume(self):
        import modal

        if self._volume is None:
            self._volume = modal.Volume.from_name(self.volume_name, create_if_missing=True, version=2)
        return self._volume

    def image(self):
        """The base image with sshd, rsync, pinned extras, and pre-installed static
        third-party Python dependencies (spellbreaker itself is still shipped via rsync
        and installed with `--no-deps` so code edits never invalidate this cached layer)."""
        import modal

        if self._image is None:
            def _pip_cmd(args: str) -> str:
                return f"(command -v uv >/dev/null && uv pip install --system -q {args} || python3 -m pip install -q {args})"

            image = (modal.Image.from_registry(self.image_ref).entrypoint([])
                     .apt_install("openssh-server", "rsync", "curl", "git"))  # git: pip installs from commits
            if self.image_pip:
                image = image.run_commands(_pip_cmd(" ".join(map(shlex.quote, self.image_pip))))
            if self.image_run:
                image = image.run_commands(*self.image_run)
            dep_layers = _static_image_dep_layers(self.command)
            if dep_layers:
                keep = ("import importlib.metadata as m, re; "
                        "print('\\n'.join(sorted({f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions() "
                        "if re.fullmatch(KEEP, d.metadata['Name'] or '', re.I)})))").replace("KEEP", repr(KEEP_PINNED))
                keep_prefix = f"python3 -c {shlex.quote(keep)} > /tmp/keep.txt && "
                for idx, layer in enumerate(dep_layers):
                    pkgs = " ".join(shlex.quote(d) for d in layer)
                    prefix = keep_prefix if idx == 0 else ""
                    image = image.run_commands(prefix + _pip_cmd(f"-c /tmp/keep.txt {pkgs}"))
            if _needs_bfcl(self.command):
                # bfcl-eval pins old versions of its transitive deps; only its data and
                # checkers are used, so install it with --no-deps (see evals/bfcl.py).
                image = image.run_commands(_pip_cmd("--no-deps bfcl-eval"))
            self._image = image
        return self._image

    def helper_image(self):
        """Slim CPU image for model downloads and export transfers: avoids pulling the
        ~20 GB CUDA/vLLM base image onto helper Sandboxes."""
        import modal

        if self._helper_image is None:
            if not hasattr(modal, "Image"):
                return self.image()
            self._helper_image = (modal.Image.debian_slim(python_version="3.12")
                                  .apt_install("openssh-server", "rsync")
                                  .pip_install(*_helper_hf_hub_specs()))
        return self._helper_image

    def gpu_spec(self) -> str | None:
        return f"{self.gpu}:{self.gpus}" if self.gpus else None

    # -- machines ------------------------------------------------------------
    def plan_disk(self) -> int:
        return 0  # the run is on the Volume, which grows as needed

    def create(self, gpu: str | None, hours: float, helper: bool = False, *, attach_secrets: bool = False):
        """A Sandbox serving SSH on a pinned host key, with the Volume mounted; None if
        Modal would not start one. A helper (the model download, the exports download)
        gets a slim CPU-only image and 8 vCPUs instead of the job's. `attach_secrets`
        explicitly opts a `prepare()` helper into `self.modal_secrets` for gated repos."""
        import modal

        if self.keys is None:
            self.keys = Path(tempfile.mkdtemp(prefix="spellbreaker-modal-keys-"))
        _, client_pub = keypair(self.keys, "client") if not (self.keys / "client").exists() else \
            (None, (self.keys / "client.pub").read_text().strip())
        host_key, host_pub = keypair(self.keys, "host")
        secret = modal.Secret.from_dict({"SPELLBREAKER_AUTHORIZED_KEY": client_pub,
                                         "SPELLBREAKER_HOST_KEY": host_key, "VOL": MOUNT,
                                         "HF_XET_HIGH_PERFORMANCE": "1"})
        secrets = [secret]
        if (not helper or attach_secrets) and self.modal_secrets:
            secrets.extend(modal.Secret.from_name(s) for s in self.modal_secrets)
        create_kwargs = dict(
            app=self.app(), image=self.helper_image() if helper else self.image(), name=None, secrets=secrets,
            volumes={MOUNT: self.volume()}, gpu=None if helper else gpu,
            cpu=HELPER_CPU if helper else self.cpu, memory=(HELPER_MEMORY_GB if helper else self.memory_gb) * 1024,
            timeout=int(hours * 3600),
            unencrypted_ports=[22],
        )
        # Modal 1.4+ removed the `tags=` kwarg from `Sandbox.create`; pass it only when supported.
        try:
            sig = inspect.signature(modal.Sandbox.create)
            if "tags" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                create_kwargs["tags"] = {"spellbreaker": self.name}
        except (TypeError, ValueError):
            pass
        sandbox = None
        try:
            sandbox = modal.Sandbox.create("bash", "-c", BOOT, **create_kwargs)
            if self.stop.is_set():
                sandbox.terminate(wait=True)
                return None
            tunnel = sandbox.tunnels(timeout=600)[22]
        except BaseException as error:  # noqa: BLE001 - terminate immediately so no orphan bills
            if sandbox is not None:
                try:
                    sandbox.terminate(wait=True)
                except Exception:
                    pass
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            self.log(f"could not start a Modal Sandbox ({type(error).__name__}: {error})")
            self.no_capacity = type(error).__name__ == "ResourceExhaustedError"
            return None
        self.host, self.port = tunnel.tcp_socket
        known = self.keys / "known_hosts"
        known.write_text(f"[{self.host}]:{self.port} {host_pub}\n")
        self.ssh_options = ["-i", str(self.keys / "client"), "-o", "IdentitiesOnly=yes",
                            "-o", f"UserKnownHostsFile={known}", "-o", "StrictHostKeyChecking=yes",
                            "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15",
                            *SSH_CONTROL]
        return sandbox

    def reachable(self, stoppable: bool = True) -> bool:
        """SSH answers. The exports download is not `stoppable`: a stopped run still
        brings its models home."""
        deadline = time.monotonic() + 600  # up to 10 minutes wall-clock; sshd comes up in seconds
        while True:
            if stoppable and self.stop.is_set():
                return False
            if self.ssh("true", timeout=30).returncode == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(3)

    def rent(self) -> bool:
        if self.stop.is_set():
            return False
        hours = min(self.max_hours + 0.5, MAX_SANDBOX_HOURS)
        what = f"{self.gpus}x {self.gpu}" if self.gpus else "CPU only"
        self.log(f"starting a Modal Sandbox ({what}, {self.cpu:g} CPU, {self.memory_gb} GiB, "
                 f"Volume {self.volume_name}, at most {hours:g} h)")
        began = time.time()
        self.sandbox = self.create(self.gpu_spec(), hours)
        if self.sandbox is None and self.no_capacity:
            self.waited_s += time.time() - began
        # Modal has no GPUs of the kind free: try again every few minutes for some hours. A
        # Sandbox that never starts bills nothing.
        give_up = time.time() + CAPACITY_RETRY_HOURS * 3600  # wall time: each request is held a while too
        while self.sandbox is None and self.no_capacity and time.time() < give_up:
            self.log(f"no {what} free on Modal; trying again in {CAPACITY_RETRY_MINUTES} minute(s)")
            if self.stop.wait(CAPACITY_RETRY_MINUTES * 60):
                return False
            began = time.time()
            self.sandbox = self.create(self.gpu_spec(), hours)
            if self.sandbox is None:  # Modal held the request this long before saying no
                self.waited_s += time.time() - began
            self.waited_s += CAPACITY_RETRY_MINUTES * 60
        if self.sandbox is None:
            return False
        self.instance = self.sandbox.object_id
        if self.reachable():
            self.log(f"running as {self.instance} at {self.host}:{self.port}")
            return True
        self.destroy("unreachable over SSH")
        return False

    def gone(self) -> bool:
        """Ended (preempted, timed out, or failed); a failed check is no evidence either way."""
        if self.sandbox is None:
            return True
        try:
            return self.sandbox.poll() is not None
        except Exception:  # noqa: BLE001
            return False

    def sync(self) -> bool:
        """Commit the Volume's pending writes (Modal also commits every few seconds)."""
        if self.sandbox is not None and self.host:
            return self.ssh(f"sync {MOUNT}", timeout=900).returncode == 0
        return True

    def destroy(self, why: str) -> None:
        self.tunnel_stop.set()
        self._kill_tunnel_proc()
        if self.sandbox is None:
            return
        for _ in range(10):  # confirm it ended: a Sandbox left running keeps billing
            try:
                self.sandbox.terminate(wait=True)
                if self.sandbox.poll() is not None:
                    self.log(f"terminated Sandbox {self.instance} ({why})")
                    break
            except Exception as error:  # noqa: BLE001
                self.log(f"terminate failed ({error}); retrying")
            time.sleep(10)
        else:
            self.log(f"SANDBOX {self.instance} NOT CONFIRMED TERMINATED after 10 tries ({why}): "
                     f"check `modal container list` and stop it by hand")
        self.sandbox = self.instance = None

    # -- the job -------------------------------------------------------------
    def push_cached_steps(self) -> None:
        """The Volume keeps the run between Sandboxes, so a copy from here would only
        overwrite newer files with older ones. A run whose Volume is new gets the cached
        steps from here."""
        if self.ssh(f"test -d /workspace/runs/{self.name}", timeout=150).returncode == 1:
            super().push_cached_steps()

    def install(self) -> bool:
        """Fast `--no-deps --no-build-isolation` install of shipped spellbreaker into the
        cached Modal image (whose third-party deps are already installed); falls back to
        full Driver.install() if any import fails. Slow quant-tool builds (`--gguf`) run
        in a separate 3600s step so long CMake builds never time out at 600s and trigger
        a colliding second install."""
        modules = ""
        pkgs = "-e /workspace/spellbreaker"
        if "--nvfp4" in self.command:
            modules += ", modelopt"
        if "--harmbench" in self.command:
            modules += ", spacy"
        if "--agentdojo" in self.command:
            modules += ", agentdojo"
        if _needs_bfcl(self.command):
            modules += ", bfcl_eval"
        if self.command and self.command[0] == "abliterate":
            modules += ", abliterix, optuna, peft"
            pkgs += " -e /workspace/spellbreaker/abliterix"
        fast = (
            "cd /workspace && (command -v uv >/dev/null 2>&1 "
            f"&& uv pip install --system -q --no-deps --no-build-isolation {pkgs} "
            f"|| python3 -m pip install -q --no-deps --no-build-isolation {pkgs}) "
            "> /workspace/out/setup.log 2>&1 "
            f"&& python3 -c 'import spellbreaker, vllm, torch{modules}"
            + ("; assert torch.cuda.is_available()" if self.gpus else "") + "' "
            ">> /workspace/out/setup.log 2>&1"
        )
        if self.ssh(fast, timeout=600).returncode != 0:
            if self.stop.is_set():
                return False
            err_tail = (self.ssh("tail -c 800 /workspace/out/setup.log", timeout=30).stdout or "").strip()
            self.log(
                "fast --no-deps install fell back to full dependency install"
                + (f": {err_tail.splitlines()[-1]}" if err_tail else "")
            )
            return super().install()
        tool_steps = []
        if "--gguf" in self.command:
            tool_steps.append("python3 -m pip install -q cmake >> /workspace/out/setup.log 2>&1 "
                              "&& python3 -c 'from spellbreaker.quant import llamacpp; llamacpp.ensure()' "
                              ">> /workspace/out/setup.log 2>&1")
        if tool_steps:
            tools_cmd = "cd /workspace && " + " && ".join(tool_steps)
            for attempt in range(3):
                result = self.ssh(tools_cmd, timeout=3600)
                if result.returncode == 0 or self.stop.is_set():
                    break
                self.log(f"quant tool setup attempt {attempt + 1} failed; retrying on this machine")
                time.sleep(30)
            if result.returncode != 0:
                self.log("setup failed; see /workspace/out/setup.log on the machine")
                self.rsync(f"root@{self.host}:/workspace/out/setup.log", str(self.local / "setup.log"))
                return False
        return True

    def prepare(self) -> bool:
        """Download the command's Hub models into the Volume from a CPU Sandbox, driven
        over SSH like the job (a download of hundreds of GB outlives any one connection)."""
        if self.prepare_models:
            pinned_repos = {repo for repo, _, _ in self.pins}
            models, best_effort = _split_hub_models(
                self.command, local_run_dir=self.local, pinned_repos=pinned_repos,
            )
        else:
            models, best_effort = [], []
        decouple_model = _baseline_decouple_model_arg(self.command) if self.prepare_models else None
        if not models and not best_effort and not self.pins and not decouple_model:
            return True
        names = (
            models
            + [f"{m} (from run.json)" for m in best_effort]
            + [f"{repo}@{revision} (as {folder})" for repo, revision, folder in self.pins]
        )
        if names:
            self.log(f"downloading {', '.join(names)} into Volume {self.volume_name} from a CPU Sandbox")
        elif decouple_model:
            self.log(f"decoupling {decouple_model} into Volume {self.volume_name} from a CPU Sandbox")
        if self.modal_secrets:
            self.sandbox = self.create(None, MAX_SANDBOX_HOURS, helper=True, attach_secrets=True)
        else:
            self.sandbox = self.create(None, MAX_SANDBOX_HOURS, helper=True)
        self.instance = self.sandbox and self.sandbox.object_id
        try:
            if self.sandbox is None or not self.reachable():
                return False
            decouple_step = ""
            if decouple_model and (decouple_model.startswith("/") or decouple_model.startswith(".")):
                repo_src = Path(__file__).resolve().parents[3] / "src" / "spellbreaker"
                if repo_src.is_dir():
                    remote_run_dir = _baseline_decouple_run_dir(self.command, f"{MOUNT}/runs/{self.name}")
                    remote_decoupled = f"{remote_run_dir.rstrip('/')}/decoupled"
                    self.ssh("mkdir -p /workspace/spellbreaker/src", timeout=60)
                    if self.rsync(f"{repo_src}/", f"root@{self.host}:/workspace/spellbreaker/src/spellbreaker/",
                                  "--exclude", "__pycache__", "--exclude", "*.pyc"):
                        decouple_step = (
                            f" && (PYTHONPATH=/workspace/spellbreaker/src python3 -c "
                            f"{shlex.quote(_PREPARE_DECOUPLE_SCRIPT)} "
                            f"{shlex.quote(decouple_model)} {shlex.quote(remote_decoupled)} "
                            f">> out/prepare.log 2>&1 || echo '[prepare/decouple] ERROR: CPU decouple failed' >> out/prepare.log)"
                        )
            # A pinned revision shares the cache's blobs with any other revision of its repo;
            # its folder is a link to the snapshot, replaced if it pointed elsewhere.
            job = (
                f"cd /workspace && HF_XET_HIGH_PERFORMANCE=1 python3 -c {shlex.quote(PIN_SCRIPT)} "
                f"{shlex.quote(json.dumps(models))} {shlex.quote(json.dumps(self.pins))} {MOUNT}/hf/hub "
                f"{shlex.quote(json.dumps(best_effort))} "
                f"> out/prepare.log 2>&1{decouple_step} && sync {MOUNT} && touch out/PREPARED || touch out/PREPARE_FAILED"
            )
            self.ssh(f"setsid nohup bash -c {shlex.quote(job)} > /dev/null 2>&1 < /dev/null &", timeout=60)
            last_gone_check = time.monotonic()
            while not self.stop.wait(5):
                marker_res = self.ssh("ls /workspace/out", timeout=150)
                tokens = set((marker_res.stdout or "").split())
                if "PREPARED" in tokens:
                    self.log("models downloaded into the Volume")
                    return True
                now = time.monotonic()
                check_gone = marker_res.returncode != 0 or (now - last_gone_check >= 30)
                if check_gone:
                    last_gone_check = now
                if "PREPARE_FAILED" in tokens or (check_gone and self.gone()):
                    tail = self.ssh("tail -c 2000 /workspace/out/prepare.log", timeout=150).stdout
                    self.log("model download failed: " + tail)
                    return False
            self.log("stopped during the download")
            return False
        finally:
            self.destroy("model download ended")

    def _copy_back_run_files_only(self) -> bool:
        """Copy run metadata/reports/logs (preserving `cache/base_anchor_refs.pt` and
        `cache/kl_base.pt`) from `/workspace/runs/<name>/` with retries."""
        source, target = f"root@{self.host}:/workspace/runs/{self.name}/", f"{self.local}/"
        for attempt in range(3):
            if self.rsync(source, target, *MODAL_FINAL_COPY_BACK_FILTER):
                return True
            self.log(f"final copy of the run attempt {attempt + 1} failed")
        self.log("RUN NOT FULLY COPIED: run files remain on the persistent Volume")
        return False

    def finish_run(self, why: str) -> bool:
        """Flush `run.log` and commit the Volume, terminate the billed GPU Sandbox
        immediately, then copy run files and exports from a single CPU helper Sandbox."""
        if not self.gpus:
            # Already running on a CPU Sandbox — copy directly without booting a second CPU helper.
            if self.sandbox is not None and self.host:
                self.rsync(f"root@{self.host}:/workspace/out/run.log", str(self.local / "run.log"))
                ok = self._copy_back_run_files_only()
                if not self.fetch_exports_on_finish:
                    self.log("skipping export download (--no-fetch-exports or --hf-repo; exports remain on Volume)")
                elif self._model_dirs() != []:
                    kept = (f"still on Volume {self.volume_name}, under runs/{self.name} (spellbreaker remote "
                            f"--provider modal --fetch-exports --name {self.name})")
                    ok = self._download_model_dirs(kept) and ok
                self.sync()
                self.destroy(why)
                return ok
            return self.fetch_exports(include_run_files=True, download_models=self.fetch_exports_on_finish)

        if self.sandbox is not None and self.host:
            from .. import timing as _timing

            rate = self._remote_hourly_rate()
            # `/workspace/out/run.log` is container-local (not on the Volume), so grab it first.
            self.rsync(f"root@{self.host}:/workspace/out/run.log", str(self.local / "run.log"))
            _t_sync0 = time.monotonic()
            sync_ok = self.sync()
            _timing.record_remote_phase(
                self.PROVIDER, "volume_sync", time.monotonic() - _t_sync0,
                gpu_billed=True, hourly_rate=rate, detail=self.name, succeeded=sync_ok,
                analytics_file=self._remote_analytics_file(),
            )
            if not sync_ok:
                self.log("Volume sync failed on GPU Sandbox; copying run files and exports directly before teardown")
                _t_fb0 = time.monotonic()
                ok_copy = self.copy_back()
                ok_exp = True
                if not self.fetch_exports_on_finish:
                    self.log("skipping export download (--no-fetch-exports or --hf-repo; exports may not be synced to Volume)")
                elif self._model_dirs() != []:
                    kept = (f"Volume sync failed; check Volume {self.volume_name} under runs/{self.name} "
                            f"(spellbreaker remote --provider modal --fetch-exports --name {self.name})")
                    ok_exp = self._download_model_dirs(kept)
                _timing.record_remote_phase(
                    self.PROVIDER, "fallback_gpu_download", time.monotonic() - _t_fb0,
                    gpu_billed=True, hourly_rate=rate, detail=self.name, succeeded=(ok_copy and ok_exp),
                    analytics_file=self._remote_analytics_file(),
                )
                self.destroy(why)
                return ok_copy and ok_exp
            self.destroy(f"{why} (transferring outputs via CPU Sandbox)")
        from .. import timing as _timing

        _t_fetch0 = time.monotonic()
        ok_fetch = self.fetch_exports(include_run_files=True, download_models=self.fetch_exports_on_finish)
        _timing.record_remote_phase(
            self.PROVIDER, "download_exports", time.monotonic() - _t_fetch0,
            gpu_billed=False, detail=self.name, succeeded=ok_fetch,
            analytics_file=self._remote_analytics_file(),
        )
        return ok_fetch

    def download_exports(self) -> bool:
        """The run's models, copied here from a CPU Sandbox after the GPU Sandbox is
        terminated: they are on the Volume, so no GPU waits for the transfer."""
        if not self.fetch_exports_on_finish:
            if self.sandbox is not None:
                self.sync()
            self.log("skipping export download (--no-fetch-exports or --hf-repo; exports remain on Volume)")
            return True
        if self.sandbox is not None:
            self.sync()
            if self._model_dirs() == []:
                return True  # nothing exported (an eval run)
            self.destroy("the exports download from a CPU Sandbox")
        return self.fetch_exports()

    def fetch_exports(self, *, include_run_files: bool = False, download_models: bool = True) -> bool:
        """Download the run's exports/release (and optionally final run files) from its
        Volume through a single CPU Sandbox."""
        kept = (f"still on Volume {self.volume_name}, under runs/{self.name} (spellbreaker remote "
                f"--provider modal --fetch-exports --name {self.name})")
        try:
            self.log("starting a CPU Sandbox to download "
                     + ("run files and exports" if (include_run_files and download_models)
                        else ("run files" if include_run_files else "the exports")))
            self.sandbox = self.create(None, MAX_SANDBOX_HOURS, helper=True)
            self.instance = self.sandbox and self.sandbox.object_id
            if self.sandbox is None or not self.reachable(stoppable=False):
                label = (
                    "RUN FILES AND EXPORTS NOT DOWNLOADED"
                    if (include_run_files and download_models)
                    else ("RUN FILES NOT DOWNLOADED" if include_run_files else "EXPORTS NOT DOWNLOADED")
                )
                self.log(f"{label}: no Sandbox to download from; {kept}")
                return False
            ok = True
            if include_run_files:
                ok = self._copy_back_run_files_only() and ok
            if not download_models:
                self.log("skipping export download (--no-fetch-exports or --hf-repo; exports remain on Volume)")
                return ok
            if self._model_dirs() == []:
                self.log("no exports on the Volume")
                return ok
            return self._download_model_dirs(kept) and ok
        finally:
            self.destroy("exports download ended")

    def _remote_hourly_rate(self) -> float | None:
        price = GPU_PRICES.get(self.gpu)
        return float(price * self.gpus) if (price and self.gpus > 0) else None

    def run(self, dry_run: bool = False, fetch_exports: bool = False) -> int:
        if dry_run:
            price = GPU_PRICES.get(self.gpu)
            if self.prepare_models:
                pinned_repos = {repo for repo, _, _ in self.pins}
                req_m, best_m = _split_hub_models(
                    self.command, local_run_dir=self.local, pinned_repos=pinned_repos,
                )
                prep_downloads = req_m + best_m
            else:
                prep_downloads = []
            print(json.dumps({"provider": "modal", "gpu": self.gpu_spec(), "cpu": self.cpu,
                              "memory_gib": self.memory_gb, "gpu_dollars_per_hour":
                                  price * self.gpus if price and self.gpus else None,
                              "volume": self.volume_name, "image": self.image_ref, "image_pip": self.image_pip,
                              "image_run": self.image_run, "prepare_downloads": prep_downloads,
                              "pinned_models": self.pins, "command": self.command,
                              "local_run": str(self.local), "exports_to": str(self.exports_to),
                              "max_hours": self.max_hours, "tunnel_ports": self.tunnel_ports}, indent=1))
            return 0
        self._install_signal_handlers()
        try:
            if fetch_exports:
                return 0 if self.fetch_exports(include_run_files=True) else 1
            from .. import timing as _timing

            _t_prep0 = time.monotonic()
            prep_ok = self.prepare()
            _timing.record_remote_phase(
                self.PROVIDER, "prepare", time.monotonic() - _t_prep0,
                gpu_billed=False, detail=self.name, succeeded=prep_ok,
                analytics_file=self._remote_analytics_file(),
            )
            if not prep_ok:
                return 1
            return super().run()
        finally:
            if self.keys is not None:
                import shutil

                shutil.rmtree(self.keys, ignore_errors=True)
                self.keys = None
