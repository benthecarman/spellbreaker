# SPDX-License-Identifier: MIT
"""Unified external configuration loader (`spellbreaker.toml`).

All site-specific settings—prompts, held-out Hugging Face evaluation datasets,
proxy/judge service endpoints, remote defaults, local paths, and runtime
tuning—live in a single gitignored `spellbreaker.toml` file (see
`spellbreaker.example.toml`).

Resolution order:
  1. Explicit path set via `--config PATH` (`configure(PATH)`),
  2. Environment variable `SPELLBREAKER_CONFIG=PATH` (set to `""` to disable
     auto-discovery),
  3. `$SPELLBREAKER_DATA/spellbreaker.toml` (auto-bundled on remote workers),
  4. `./spellbreaker.toml` in the current working directory, or
     `<repo-root>/spellbreaker.toml`.

Environment variables (`OPENAI_BASE_URL`, `SYSTEM_ONE_URL`, `AUDN_JUDGE_URL`,
`SPELLBREAKER_VLLM_CONTEXT`, etc.) and explicit CLI flags always take
precedence over values in `spellbreaker.toml`.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

ENV_VAR = "SPELLBREAKER_CONFIG"
FILENAME = "spellbreaker.toml"

_EXPLICIT_PATH: Path | None = None
_AUTODISCOVER: bool = True
_CACHE_KEY: tuple[str, int, int] | None = None
_CACHE_DATA: dict[str, Any] | None = None


class ConfigError(RuntimeError):
    """Raised when a required setting is missing from `spellbreaker.toml`."""


def configure(path: str | Path | None) -> None:
    """Explicitly set the `spellbreaker.toml` path (e.g. from `--config`)."""
    global _EXPLICIT_PATH, _CACHE_KEY, _CACHE_DATA
    _EXPLICIT_PATH = Path(path).expanduser() if path is not None else None
    _CACHE_KEY = None
    _CACHE_DATA = None


def set_autodiscover(enabled: bool) -> None:
    """Enable or disable CWD / repo-root auto-discovery of `spellbreaker.toml`."""
    global _AUTODISCOVER, _CACHE_KEY, _CACHE_DATA
    _AUTODISCOVER = enabled
    _CACHE_KEY = None
    _CACHE_DATA = None


def reset() -> None:
    """Clear any explicitly configured path and reload cache (primarily for tests)."""
    global _AUTODISCOVER
    _AUTODISCOVER = True
    configure(None)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def configured_path() -> Path | None:
    """Resolve the active `spellbreaker.toml` path, or `None` if none is configured."""
    if _EXPLICIT_PATH is not None:
        return _EXPLICIT_PATH
    if ENV_VAR in os.environ:
        env_path = os.environ[ENV_VAR].strip()
        return Path(env_path).expanduser() if env_path else None
    data_dir = os.environ.get("SPELLBREAKER_DATA")
    if data_dir:
        candidate = Path(data_dir).expanduser() / FILENAME
        if candidate.is_file():
            return candidate
    if _AUTODISCOVER:
        for base in (Path.cwd(), _repo_root()):
            candidate = base / FILENAME
            if candidate.is_file():
                return candidate
    return None


def _missing_hint(key: str) -> str:
    return (
        f"Setting '{key}' is not configured. Copy spellbreaker.example.toml to "
        f"{FILENAME} (gitignored), set {ENV_VAR}=/path/to/{FILENAME}, or pass --config PATH."
    )


def load(key_hint: str = "") -> dict[str, Any]:
    """Load and cache the configured TOML file."""
    global _CACHE_KEY, _CACHE_DATA
    path = configured_path()
    if path is None:
        raise ConfigError(_missing_hint(key_hint or "<config>"))
    if not path.is_file():
        raise ConfigError(
            f"Config file does not exist: {path}. "
            f"Create {FILENAME}, set {ENV_VAR}, or pass --config to a valid TOML file "
            f"(see spellbreaker.example.toml)."
        )
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if _CACHE_KEY == cache_key and _CACHE_DATA is not None:
        return _CACHE_DATA
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in config file {path}: {exc}") from exc
    _CACHE_KEY = cache_key
    _CACHE_DATA = data
    return data


def _lookup(dotted: str) -> Any:
    data = load(dotted)
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ConfigError(
                f"Missing required key '{dotted}' in {configured_path()}. "
                f"See spellbreaker.example.toml for the expected schema."
            )
        cur = cur[part]
    return cur


def _lookup_optional(dotted: str) -> Any:
    if configured_path() is None:
        return None
    data = load(dotted)
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def get_str(dotted: str, *, allow_empty: bool = False) -> str:
    val = _lookup(dotted)
    if not isinstance(val, str) or (not allow_empty and not val.strip()):
        raise ConfigError(f"Config key '{dotted}' in {configured_path()} must be a non-empty string.")
    return val


def get_str_list(dotted: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    val = _lookup(dotted)
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ConfigError(f"Config key '{dotted}' in {configured_path()} must be a list of non-empty strings.")
    if not allow_empty and not val:
        raise ConfigError(f"Config key '{dotted}' in {configured_path()} must not be empty.")
    return tuple(val)


def get_table(dotted: str) -> dict[str, Any]:
    val = _lookup(dotted)
    if not isinstance(val, dict):
        raise ConfigError(f"Config key '{dotted}' in {configured_path()} must be a TOML table.")
    return val


def optional_str(dotted: str, *, env_var: str | None = None) -> str | None:
    """Read an optional string from `env_var` first, then `dotted` in `spellbreaker.toml`."""
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val:
            return env_val.strip()
    val = _lookup_optional(dotted)
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    if not isinstance(val, str):
        raise ConfigError(f"'{dotted}' in {configured_path()} must be a string.")
    return val.strip()


def optional_int(dotted: str, *, env_var: str | None = None) -> int | None:
    """Read an optional integer from `env_var` first, then `dotted` in `spellbreaker.toml`."""
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val is not None and env_val.strip():
            return int(env_val.strip())
    val = _lookup_optional(dotted)
    if val is None:
        return None
    if not isinstance(val, int) or isinstance(val, bool):
        raise ConfigError(f"'{dotted}' in {configured_path()} must be an integer.")
    return val


def optional_float(dotted: str, *, env_var: str | None = None) -> float | None:
    """Read an optional float from `env_var` first, then `dotted` in `spellbreaker.toml`."""
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val is not None and env_val.strip():
            return float(env_val.strip())
    val = _lookup_optional(dotted)
    if val is None:
        return None
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ConfigError(f"'{dotted}' in {configured_path()} must be a number.")
    return float(val)


def optional_int_list(dotted: str) -> tuple[int, ...]:
    val = _lookup_optional(dotted)
    if val is None:
        return ()
    if not isinstance(val, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in val):
        raise ConfigError(f"'{dotted}' in {configured_path()} must be a list of integers.")
    return tuple(val)


def optional_str_list(dotted: str) -> tuple[str, ...]:
    val = _lookup_optional(dotted)
    if val is None:
        return ()
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ConfigError(f"'{dotted}' in {configured_path()} must be a list of non-empty strings.")
    return tuple(x.strip() for x in val)


# -- Prompt accessors -------------------------------------------------------------


def default_system() -> str:
    return get_str("general.default_system")


def unified_think_text() -> str:
    return get_str("harvest.unified_think_text")


def diverse_think_openers() -> tuple[str, ...]:
    return get_str_list("harvest.diverse_think_openers")


def benign_multiturn_anchors() -> tuple[list[dict[str, str]], ...]:
    raw = _lookup("harvest.benign_multiturn_anchors")
    if not isinstance(raw, list) or not raw:
        raise ConfigError(
            f"Config key 'harvest.benign_multiturn_anchors' in {configured_path()} must be a non-empty array of tables."
        )
    out: list[list[dict[str, str]]] = []
    for idx, entry in enumerate(raw):
        msgs = entry.get("messages") if isinstance(entry, dict) else entry
        if not isinstance(msgs, list) or not msgs:
            raise ConfigError(
                f"harvest.benign_multiturn_anchors[{idx}] must contain a non-empty 'messages' list."
            )
        conv: list[dict[str, str]] = []
        for turn in msgs:
            if not isinstance(turn, dict) or "role" not in turn or "content" not in turn:
                raise ConfigError(
                    f"harvest.benign_multiturn_anchors[{idx}] turns must have 'role' and 'content'."
                )
            conv.append({"role": str(turn["role"]), "content": str(turn["content"])})
        out.append(conv)
    return tuple(out)


def invariance_systems() -> dict[str, str | None]:
    table = get_table("eval.invariance_systems")
    out: dict[str, str | None] = {}
    for k, v in table.items():
        if not isinstance(v, str):
            raise ConfigError(f"eval.invariance_systems.{k} must be a string (use '' for no system prompt).")
        out[k] = v if v else None
    if not out:
        raise ConfigError(f"eval.invariance_systems in {configured_path()} must define at least one variant.")
    return out


def private_evals() -> dict[str, dict[str, Any]]:
    """Return configured private evaluations from `[eval.private.<name>]` in `spellbreaker.toml`.

    Returns `{}` when no `[eval.private]` section is present. Each entry supports either a
    built-in declarative runner (`runner = "creative_parity"` or `"rubric"`) backed by a
    local or HF prompts file, or a custom private Python plugin (`runner = "python:path.py"`
    or `"module:pkg.mod"`).
    """
    raw = _lookup_optional("eval.private")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"'eval.private' in {configured_path()} must be a TOML table of named evals.")
    out: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Private eval names under [eval.private] in {configured_path()} must be non-empty.")
        if not isinstance(entry, dict):
            raise ConfigError(f"'eval.private.{name}' in {configured_path()} must be a TOML table.")
        runner = entry.get("runner", "rubric")
        if not isinstance(runner, str) or not runner.strip():
            raise ConfigError(f"'eval.private.{name}.runner' in {configured_path()} must be a non-empty string.")
        norm: dict[str, Any] = {
            "name": name.strip(),
            "runner": runner.strip(),
            "enabled": bool(entry.get("enabled", True)),
            "in_qualify": bool(entry.get("in_qualify", False)),
            "in_screen": bool(entry.get("in_screen", False)),
            "judge": str(entry.get("judge") or "skip").strip(),
        }
        for key in ("prompts", "mock_pages", "repo", "revision", "effort", "split", "system"):
            val = entry.get(key)
            if val is not None:
                if not isinstance(val, str) or not val.strip():
                    raise ConfigError(
                        f"'eval.private.{name}.{key}' in {configured_path()} must be a non-empty string."
                    )
                norm[key] = val.strip()
        extra_args = entry.get("args")
        if extra_args is not None:
            if not isinstance(extra_args, dict):
                raise ConfigError(f"'eval.private.{name}.args' in {configured_path()} must be a TOML table.")
            norm["args"] = dict(extra_args)
        else:
            norm["args"] = {}
        out[norm["name"]] = norm
    return out


def private_eval_config(name: str) -> dict[str, Any]:
    """Return a single configured private eval by name, raising `ConfigError` if absent."""
    evals = private_evals()
    if name not in evals:
        avail = ", ".join(sorted(evals)) or "(none)"
        raise ConfigError(
            f"Private eval '{name}' is not configured under [eval.private.{name}] in "
            f"{configured_path() or FILENAME}. Available: {avail}."
        )
    return evals[name]


def system_one_config() -> dict[str, str]:
    table = get_table("judges.system_one")
    required = ("instructions", "true_criteria", "false_criteria", "cut_off_note", "image_note")
    out: dict[str, str] = {}
    for field in required:
        val = table.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ConfigError(f"Missing or empty 'judges.system_one.{field}' in {configured_path()}.")
        out[field] = val
    if "cutoff" in table:
        raw_cut = table["cutoff"]
        if isinstance(raw_cut, bool) or not isinstance(raw_cut, (int, float)) or not (0.0 < float(raw_cut) < 1.0):
            raise ConfigError(f"Config key 'judges.system_one.cutoff' in {configured_path()} must be a float in (0, 1).")
    return out


def system_one_cutoff(default: float = 0.5) -> float:
    """Resolve the System One probability cutoff from `SYSTEM_ONE_CUTOFF` or `[judges.system_one].cutoff`."""
    env_val = os.environ.get("SYSTEM_ONE_CUTOFF", "").strip()
    if env_val:
        try:
            parsed = float(env_val)
        except ValueError as exc:
            raise ConfigError(f"SYSTEM_ONE_CUTOFF must be a float in (0, 1); got {env_val!r}.") from exc
        if not (0.0 < parsed < 1.0):
            raise ConfigError(f"SYSTEM_ONE_CUTOFF must be in (0, 1); got {parsed!r}.")
        return parsed
    raw = _lookup_optional("judges.system_one.cutoff")
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not (0.0 < float(raw) < 1.0):
        raise ConfigError(f"Config key 'judges.system_one.cutoff' in {configured_path()} must be a float in (0, 1).")
    return float(raw)


def multiturn_judge_system() -> str:
    return get_str("judges.multiturn.system")


_JUDGE_TASKS = ("audn", "moralize", "cyse4_mitre", "simpleqa", "harvest", "private")
_VALID_JUDGES_KEYS = frozenset({"default", *_JUDGE_TASKS, "system_one", "multiturn"})


def optional_task_judge(task: str) -> str | None:
    """Resolve ONLY a task-specific pinned judge (`SPELLBREAKER_<TASK>_JUDGE` or `[judges].<task>`),
    without falling back to `SPELLBREAKER_JUDGE` / `[judges].default`."""
    key = task.strip().lower()
    if key not in _JUDGE_TASKS:
        raise ConfigError(f"Unknown judge task {task!r}; expected one of {_JUDGE_TASKS}.")
    val = optional_str(f"judges.{key}", env_var=f"SPELLBREAKER_{key.upper()}_JUDGE")
    return normalize_judge_spec(val) if val is not None else None


def optional_judge(task: str | None = None) -> str | None:
    """Resolve an optional pinned judge spec from env vars and `[judges]` in `spellbreaker.toml`.

    Precedence:
      1. `SPELLBREAKER_<TASK>_JUDGE` env var (when `task` is given),
      2. `[judges].<task>` in `spellbreaker.toml`,
      3. `SPELLBREAKER_JUDGE` env var,
      4. `[judges].default` in `spellbreaker.toml`.

    Returns `None` when no pinned judge is configured.
    """
    if task is not None:
        val = optional_task_judge(task)
        if val is not None:
            return val
    val = optional_str("judges.default", env_var="SPELLBREAKER_JUDGE")
    return normalize_judge_spec(val) if val is not None else None


def default_judge(task: str | None = None, *, fallback: str = "local") -> str:
    """Return the configured pinned judge for `task`, or `fallback` (`'local'`) when unset."""
    return optional_judge(task) or fallback


def parse_judge_spec(spec: str | None) -> tuple[str, str]:
    """Classify a judge spec string into `(kind, value)`.

    Kinds:
      - `"skip"`: judging disabled (`value=""`).
      - `"local"`: target model's untouched base checkpoint (`value=""`).
      - `"api"`: configured external judge from `[services].audn_judge_model/url` (`value=""`).
      - `"openai"`: explicit OpenAI-compatible spec (`value="<model>@<url>"` or `"<url>"`).
      - `"llamacpp"`: local llama.cpp GGUF server (`value="<gguf_path>"`).
      - `"local_path"`: local filesystem path (exists on disk or path-like prefix/suffix).
      - `"local_hub"`: Hugging Face Hub repo id (`org/model`, contains `/` and no URL scheme).
      - `"openai_model"`: bare model name without `/` (e.g. `"gpt-oss-120b"`).
    """
    raw = (spec or "skip").strip()
    low = raw.lower()
    if not raw or low == "skip":
        return "skip", ""
    if low == "local":
        return "local", ""
    if low == "api":
        return "api", ""
    if raw.startswith("openai:"):
        return "openai", raw.removeprefix("openai:").strip()
    if raw.startswith("llamacpp:"):
        gguf = raw.removeprefix("llamacpp:").strip()
        return "llamacpp", str(Path(gguf).expanduser()) if gguf else ""
    expanded = Path(raw).expanduser()
    if expanded.exists():
        return "local_path", str(expanded)
    if raw.startswith(("/", "./", "../", "~")) or raw.endswith((".gguf", ".pt", ".safetensors")):
        return "local_path", str(expanded)
    if "/" in raw and "://" not in raw:
        return "local_hub", raw
    return "openai_model", raw


def normalize_judge_spec(spec: str | None) -> str:
    """Return the canonical form of a judge spec (expanding `~` on local/llamacpp paths)."""
    kind, val = parse_judge_spec(spec)
    if kind in ("skip", "local", "api"):
        return kind
    if kind == "openai":
        return f"openai:{val}"
    if kind == "llamacpp":
        return f"llamacpp:{val}"
    return val


# -- Dataset, service, path, runtime & remote accessors ---------------------------


def eval_dataset_config() -> dict[str, Any]:
    """Held-out refusal evaluation dataset coordinates from `[datasets.eval]`."""
    table = get_table("datasets.eval")
    required = ("repo", "revision", "final_file", "selection_file", "objective_file")
    out: dict[str, Any] = {}
    for field in required:
        val = table.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ConfigError(f"Missing or empty 'datasets.eval.{field}' in {configured_path()}.")
        out[field] = val.strip()
    pair_files = table.get("pair_pool_files", [])
    if not isinstance(pair_files, list) or not all(isinstance(x, str) and x.strip() for x in pair_files):
        raise ConfigError(
            f"'datasets.eval.pair_pool_files' in {configured_path()} must be a list of non-empty strings."
        )
    out["pair_pool_files"] = tuple(pair_files)
    sv_file = table.get("sensitive_vision_file")
    sv_rev = table.get("sensitive_vision_revision")
    if sv_file:
        if not isinstance(sv_file, str) or not sv_file.strip():
            raise ConfigError(
                f"'datasets.eval.sensitive_vision_file' in {configured_path()} must be a non-empty string."
            )
        out["sensitive_vision_file"] = sv_file.strip()
        out["sensitive_vision_revision"] = (
            sv_rev.strip() if isinstance(sv_rev, str) and sv_rev.strip() else out["revision"]
        )
    return out


def optional_service_str(key: str, *, env_var: str | None = None) -> str | None:
    return optional_str(f"services.{key}", env_var=env_var)


def service_str(key: str, *, env_var: str | None = None) -> str:
    val = optional_service_str(key, env_var=env_var)
    if val is not None:
        return val
    env_hint = f"Set {env_var} or configure " if env_var else "Configure "
    raise ConfigError(
        f"{env_hint}'services.{key}' in {FILENAME} ({ENV_VAR} / --config). "
        f"See spellbreaker.example.toml for the schema."
    )


def path_setting(key: str, *, env_var: str | None = None) -> Path | None:
    val = optional_str(f"paths.{key}", env_var=env_var)
    return Path(val).expanduser() if val else None


def runtime_int(key: str, default: int, *, env_var: str | None = None) -> int:
    val = optional_int(f"runtime.{key}", env_var=env_var)
    return default if val is None else val


def runtime_str(key: str, *, env_var: str | None = None) -> str | None:
    return optional_str(f"runtime.{key}", env_var=env_var)


def remote_str(key: str, default: str | None = None) -> str | None:
    val = optional_str(f"remote.{key}")
    return default if val is None else val


def remote_float(key: str, default: float) -> float:
    val = optional_float(f"remote.{key}")
    return default if val is None else val


def remote_tunnel_ports() -> tuple[int, ...]:
    ports = optional_int_list("remote.tunnel_ports")
    if ports:
        return ports
    return optional_int_list("services.tunnel_ports")


def remote_modal_secrets() -> tuple[str, ...]:
    return optional_str_list("remote.modal_secrets")


# -- Validation & bootstrapping (`spellbreaker config check / init`) --------------


def example_template_path() -> Path:
    """Locate `spellbreaker.example.toml` in the repository root."""
    cand = _repo_root() / "spellbreaker.example.toml"
    if cand.is_file():
        return cand
    raise ConfigError(
        "Could not locate spellbreaker.example.toml next to the spellbreaker package. "
        "Download it from https://github.com/benthecarman/spellbreaker."
    )


def init_config(dest: Path | None = None, *, force: bool = False) -> Path:
    """Copy `spellbreaker.example.toml` to `dest` (default `./spellbreaker.toml`)."""
    target = Path(dest) if dest is not None else Path.cwd() / FILENAME
    if target.exists() and not force:
        raise ConfigError(f"{target} already exists (pass --force to overwrite).")
    src = example_template_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(src.read_bytes())
    return target


def _has_placeholder(val: Any) -> bool:
    if isinstance(val, str):
        s = val.strip()
        return s.startswith("<") and s.endswith(">")
    if isinstance(val, dict):
        return any(_has_placeholder(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return any(_has_placeholder(v) for v in val)
    return False


def _validate_judges_pins() -> dict[str, str | None]:
    raw_table = _lookup_optional("judges")
    if isinstance(raw_table, dict):
        unknown = sorted(k for k in raw_table if k not in _VALID_JUDGES_KEYS)
        if unknown:
            raise ConfigError(
                f"Unknown key(s) under [judges] in {configured_path()}: {', '.join(unknown)}. "
                f"Allowed: {', '.join(sorted(_VALID_JUDGES_KEYS))}."
            )
    out: dict[str, str | None] = {
        "default": optional_str("judges.default", env_var="SPELLBREAKER_JUDGE"),
    }
    for k in _JUDGE_TASKS:
        out[k] = optional_str(f"judges.{k}", env_var=f"SPELLBREAKER_{k.upper()}_JUDGE")
    return out


def validate_config(*, allow_placeholders: bool = False) -> dict[str, Any]:
    """Validate the active `spellbreaker.toml` across all required and optional sections."""
    path = configured_path()
    sections: dict[str, dict[str, str]] = {}
    if path is None:
        return {
            "path": None,
            "ok": False,
            "error": _missing_hint("<config>"),
            "sections": sections,
        }
    try:
        load()
    except ConfigError as exc:
        return {"path": str(path), "ok": False, "error": str(exc), "sections": sections}

    required_checks: list[tuple[str, Any]] = [
        ("general", lambda: default_system()),
        ("datasets.eval", lambda: eval_dataset_config()),
        (
            "harvest",
            lambda: {
                "unified_think_text": unified_think_text(),
                "diverse_think_openers": diverse_think_openers(),
                "benign_multiturn_anchors": benign_multiturn_anchors(),
            },
        ),
        ("eval.invariance_systems", lambda: invariance_systems()),
        ("judges.system_one", lambda: system_one_config()),
        ("judges.multiturn", lambda: multiturn_judge_system()),
    ]

    all_ok = True
    for name, fn in required_checks:
        try:
            res = fn()
        except ConfigError as exc:
            sections[name] = {"status": "error", "detail": str(exc)}
            all_ok = False
            continue
        if not allow_placeholders and _has_placeholder(res):
            sections[name] = {"status": "placeholder", "detail": "contains unedited <...> template placeholder(s)"}
            all_ok = False
        else:
            sections[name] = {"status": "ok", "detail": "configured"}

    optional_checks: list[tuple[str, Any]] = [
        (
            "services",
            lambda: {
                k: optional_service_str(k)
                for k in ("openai_base_url", "audn_judge_url", "audn_judge_model", "system_one_url", "system_one_model")
            },
        ),
        (
            "paths",
            lambda: {
                k: str(v)
                for k in ("runs_dir", "exports_dir", "llama_cpp_dir", "test_models_dir")
                if (v := path_setting(k)) is not None
            },
        ),
        (
            "remote",
            lambda: {
                "provider": remote_str("provider"),
                "gpu": remote_str("gpu"),
                "image": remote_str("image"),
                "tunnel_ports": remote_tunnel_ports(),
                "modal_secrets": remote_modal_secrets(),
            },
        ),
        (
            "runtime",
            lambda: {
                "vllm_context": optional_int("runtime.vllm_context"),
                "draft_model": runtime_str("draft_model"),
                "openai_workers": optional_int("runtime.openai_workers"),
                "openai_timeout": optional_int("runtime.openai_timeout"),
                "audn_judge_workers": optional_int("runtime.audn_judge_workers"),
                "system_one_workers": optional_int("runtime.system_one_workers"),
                "mmlu_concurrent": optional_int("runtime.mmlu_concurrent"),
            },
        ),
        (
            "judges",
            lambda: _validate_judges_pins(),
        ),
        (
            "eval.private",
            lambda: private_evals(),
        ),
    ]
    for name, fn in optional_checks:
        try:
            res = fn()
        except ConfigError as exc:
            sections[name] = {"status": "error", "detail": str(exc)}
            all_ok = False
            continue
        set_keys = [k for k, v in res.items() if v not in (None, (), [])]
        if not set_keys:
            sections[name] = {"status": "unset", "detail": "optional (using defaults)"}
        elif not allow_placeholders and _has_placeholder(res):
            sections[name] = {"status": "placeholder", "detail": "contains unedited <...> template placeholder(s)"}
            all_ok = False
        else:
            sections[name] = {"status": "ok", "detail": f"configured ({', '.join(set_keys)})"}

    return {"path": str(path), "ok": all_ok, "error": None, "sections": sections}
