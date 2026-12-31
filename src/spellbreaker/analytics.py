# SPDX-License-Identifier: MIT
"""Zero-GPU run-wide timing analyzer, bottleneck detector, and run-to-run comparator.

Reads `<RUN>/analytics.jsonl` (job-side events) and `<RUN>/remote_analytics.jsonl`
(host-side remote driver events, never clobbered by rsync copy-back), and merges any
uncovered legacy `**/timing.json` files so both new and historical runs can be profiled
with `spellbreaker profile --run DIR`.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .timing import format_duration


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def _load_json_opt(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None


def _load_analytics_events(run_dir: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for fname in ("analytics.jsonl", "remote_analytics.jsonl"):
        p = run_dir / fname
        if not p.is_file():
            continue
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and obj.get("kind"):
                            events.append(obj)
                    except json.JSONDecodeError:
                        continue
        except (OSError, UnicodeError):
            continue
    return events


def _discover_timing_files(run_dir: Path) -> list[tuple[Path, str, dict[str, Any]]]:
    """Find `timing.json` / `*_timing.json` files under `run_dir` (sorted stably)."""
    found: list[tuple[Path, str, dict[str, Any]]] = []
    seen: set[Path] = set()
    for pat in ("timing.json", "*_timing.json"):
        for p in sorted(run_dir.rglob(pat)):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            data = _load_json_opt(p)
            if not data or not isinstance(data.get("phases"), dict):
                continue
            try:
                rel = p.relative_to(run_dir)
                parent = str(rel.parent)
                scope = data.get("label") or "stage"
                stage_key = f"{parent}/{scope}" if parent != "." else str(scope)
            except ValueError:
                stage_key = str(data.get("label") or p.stem)
            found.append((rp, stage_key, data))
    return found


def analyze_run(run_dir: Path, *, hourly_rate: float | None = None) -> dict[str, Any]:
    """Aggregate all timing, vLLM, training, and remote telemetry under `run_dir`
    and flag concrete performance bottlenecks."""
    run_dir = Path(run_dir)
    run_state = _load_json_opt(run_dir / "run.json") or {}
    events = _load_analytics_events(run_dir)
    timing_files = _discover_timing_files(run_dir)

    stage_totals: dict[str, float] = defaultdict(float)
    stage_unaccounted: dict[str, float] = defaultdict(float)
    leaf_phase_totals: dict[tuple[str, str], dict[str, Any]] = {}
    vllm_loads: list[dict[str, Any]] = []
    vllm_gens: list[dict[str, Any]] = []
    train_breakdowns: list[dict[str, Any]] = []
    remote_phases: list[dict[str, Any]] = []
    probe_events: list[dict[str, Any]] = []

    covered_timing_rels: set[str] = set()
    covered_timing_abs: set[Path] = set()
    top_phase_sum_by_stage: dict[str, float] = defaultdict(float)
    stages_with_top_summary: set[str] = set()
    run_dir_resolved = run_dir.resolve()

    for ev in events:
        kind = ev.get("kind")
        st = str(ev.get("stage") or ev.get("label") or "unscoped")
        if kind == "phase":
            ph = str(ev.get("phase") or "unknown")
            el = max(0.0, _safe_float(ev.get("elapsed_s")))
            lbl = str(ev.get("label") or st)
            depth = _safe_int(ev.get("depth"), 0)
            has_children = bool(ev.get("has_children", False))
            if ev.get("out_path"):
                raw_op = str(ev["out_path"])
                op_p = Path(raw_op)
                if not op_p.is_absolute():
                    covered_timing_rels.add(op_p.as_posix())
                else:
                    try:
                        rp_op = op_p.resolve()
                        covered_timing_abs.add(rp_op)
                        covered_timing_rels.add(rp_op.relative_to(run_dir_resolved).as_posix())
                    except (OSError, ValueError):
                        pass
            # Only sum top-level phases (depth == 0) per stage to avoid ~2x nested double-counting.
            if depth == 0:
                top_phase_sum_by_stage[st] += el
            # Only report leaf phases in `top_phases` / `dominant_phase` so outer wrappers
            # (e.g. `base_qualify`, `phase2a_lora_gen`) don't double-count their inner phases.
            if not has_children:
                key = (lbl, ph)
                rec = leaf_phase_totals.setdefault(
                    key, {"stage": lbl, "phase": ph, "elapsed_s": 0.0, "count": 0, "failed": 0}
                )
                rec["elapsed_s"] = round(rec["elapsed_s"] + el, 2)
                rec["count"] += 1
                if not ev.get("succeeded", True):
                    rec["failed"] += 1
                if ev.get("detail"):
                    rec["last_detail"] = str(ev["detail"])
        elif kind == "stage_summary":
            depth = _safe_int(ev.get("depth"), 0)
            if depth == 0:
                el = max(0.0, _safe_float(ev.get("elapsed_s")))
                stage_totals[st] = round(stage_totals[st] + el, 2)
                stages_with_top_summary.add(st)
        elif kind == "vllm_load":
            vllm_loads.append(ev)
        elif kind == "vllm_gen":
            vllm_gens.append(ev)
        elif kind == "train_breakdown":
            train_breakdowns.append(ev)
        elif kind == "remote_phase":
            remote_phases.append(ev)
        elif kind == "probe_context":
            probe_events.append(ev)

    # Compute unaccounted gaps for event-backed stages (including stages with 0 depth-0 phases),
    # and backfill stages with phases but no stage_summary.
    for st in stages_with_top_summary:
        psum = top_phase_sum_by_stage.get(st, 0.0)
        stage_unaccounted[st] = round(max(0.0, stage_totals[st] - psum), 2)
    for st, psum in top_phase_sum_by_stage.items():
        if st not in stages_with_top_summary:
            stage_totals[st] = round(stage_totals[st] + psum, 2)

    # Merge legacy timing.json files not already covered by analytics.jsonl (matched by relative path
    # so remote copy-backs and moved run dirs never double-count, while historical `r1/timing.json`
    # survives when `r2` emits events). Deduplicate wrapper `baseline_timing.json` when inner
    # `base/timing.json` or `base/screen/timing.json` exist.
    timing_paths = {rp for rp, _, _ in timing_files}
    has_inner_base_timing = any(
        rp in timing_paths
        for rp in (
            (run_dir / "base" / "timing.json").resolve(),
            (run_dir / "base" / "screen" / "timing.json").resolve(),
        )
    )
    for rp, stage_key, tdata in timing_files:
        try:
            rel_s = rp.relative_to(run_dir_resolved).as_posix()
        except ValueError:
            rel_s = ""
        if rp in covered_timing_abs or (rel_s and rel_s in covered_timing_rels):
            continue
        if has_inner_base_timing and rp.name == "baseline_timing.json":
            continue
        tot = max(0.0, _safe_float(tdata.get("total_s")))
        phases_d = tdata.get("phases") or {}
        if not isinstance(phases_d, dict):
            phases_d = {}
        psum = sum(max(0.0, _safe_float(v)) for v in phases_d.values())
        stage_totals[stage_key] = round(stage_totals[stage_key] + max(tot, psum), 2)
        unacc_raw = tdata.get("unaccounted_s")
        unacc = max(0.0, _safe_float(unacc_raw)) if unacc_raw is not None else max(0.0, tot - psum)
        stage_unaccounted[stage_key] = round(stage_unaccounted[stage_key] + unacc, 2)
        for ph, val in phases_d.items():
            el = max(0.0, _safe_float(val))
            key = (stage_key, str(ph))
            rec = leaf_phase_totals.setdefault(
                key, {"stage": stage_key, "phase": str(ph), "elapsed_s": 0.0, "count": 0, "failed": 0}
            )
            rec["elapsed_s"] = round(rec["elapsed_s"] + el, 2)
            rec["count"] += 1

    # Also include remote phases in total if no local stage totals exist
    total_wall_s = round(sum(stage_totals.values()), 2)
    if total_wall_s <= 0.0 and remote_phases:
        total_wall_s = round(sum(max(0.0, _safe_float(r.get("elapsed_s"))) for r in remote_phases), 2)

    denom = max(1e-6, total_wall_s)
    top_phases = sorted(
        (
            {**rec, "share_pct": round((rec["elapsed_s"] / denom) * 100.0, 1)}
            for rec in leaf_phase_totals.values()
        ),
        key=lambda r: -r["elapsed_s"],
    )

    # vLLM load summary — group by (stage, pid, model_name) so separate CLI invocations never
    # trigger false `redundant_vllm_reload` flags.
    total_load_s = round(sum(max(0.0, _safe_float(x.get("elapsed_s"))) for x in vllm_loads), 2)
    cold_loads = [x for x in vllm_loads if x.get("cold_autotune") or _safe_float(x.get("elapsed_s")) >= 300.0]
    loads_by_inv_model: dict[tuple[str, int, str], int] = defaultdict(int)
    for x in vllm_loads:
        loads_by_inv_model[(
            str(x.get("stage") or "unknown"),
            _safe_int(x.get("pid"), 0),
            str(x.get("model_name") or x.get("model") or "?"),
        )] += 1

    # vLLM generation summary
    total_gen_s = round(sum(max(0.0, _safe_float(x.get("elapsed_s"))) for x in vllm_gens), 2)
    total_gen_toks = sum(_safe_int(x.get("out_tokens")) for x in vllm_gens)
    total_gen_loops = sum(_safe_int(x.get("loops")) for x in vllm_gens)
    total_gen_len_hits = sum(_safe_int(x.get("length_hits")) for x in vllm_gens)
    total_tail_drain_s = round(sum(max(0.0, _safe_float(x.get("tail_drain_s"))) for x in vllm_gens), 2)

    # Remote billing summary: only count est_cost_usd on GPU-billed phases.
    remote_gpu_s = round(
        sum(max(0.0, _safe_float(r.get("elapsed_s"))) for r in remote_phases if r.get("gpu_billed")), 2
    )
    remote_cpu_s = round(
        sum(max(0.0, _safe_float(r.get("elapsed_s"))) for r in remote_phases if not r.get("gpu_billed")), 2
    )
    remote_non_cmd_gpu_s = round(
        sum(
            max(0.0, _safe_float(r.get("elapsed_s")))
            for r in remote_phases
            if r.get("gpu_billed") and r.get("phase") not in ("gpu_command", "run_command")
        ),
        2,
    )
    recorded_cost_usd = sum(
        max(0.0, _safe_float(r.get("est_cost_usd"))) for r in remote_phases if r.get("gpu_billed")
    )
    # Explicit user `--hourly-rate` applies to wall time; otherwise prefer exact recorded GPU cost
    # from remote driver events (never apply a remote GPU rate to local/CPU-only stages).
    if hourly_rate is not None and hourly_rate > 0:
        eff_rate: float | None = float(hourly_rate)
        est_cost_usd = round((total_wall_s / 3600.0) * eff_rate, 3) if total_wall_s > 0 else 0.0
    elif recorded_cost_usd > 0:
        eff_rate = None
        est_cost_usd = round(recorded_cost_usd, 3)
    else:
        eff_rate = None
        est_cost_usd = None

    # Automatic bottleneck detection
    hotspots: list[dict[str, Any]] = []

    for rec in top_phases[:5]:
        if rec["elapsed_s"] >= 60.0 and (rec["share_pct"] >= 20.0 or rec["elapsed_s"] >= 600.0):
            hotspots.append({
                "severity": "HOTSPOT" if rec["share_pct"] >= 35.0 or rec["elapsed_s"] >= 1800.0 else "WARN",
                "code": "dominant_phase",
                "stage": rec["stage"],
                "subject": rec["phase"],
                "elapsed_s": rec["elapsed_s"],
                "share_pct": rec["share_pct"],
                "detail": (
                    f"{rec['stage']}:{rec['phase']} took {format_duration(rec['elapsed_s'])} "
                    f"({rec['share_pct']:.1f}% of run, {rec['count']}x)"
                ),
            })

    for x in cold_loads:
        el = max(0.0, _safe_float(x.get("elapsed_s")))
        hotspots.append({
            "severity": "HOTSPOT" if el >= 600.0 else "WARN",
            "code": "cold_autotune",
            "stage": str(x.get("stage") or "unknown"),
            "subject": str(x.get("model_name") or x.get("model") or "vllm"),
            "elapsed_s": round(el, 2),
            "share_pct": round((el / denom) * 100.0, 1) if total_wall_s > 0 else 0.0,
            "detail": (
                f"vLLM cold load/autotune of {x.get('model_name') or x.get('model')} "
                f"took {format_duration(el)} (spec={'on' if x.get('spec_enabled') else 'off'}, "
                f"lora={'on' if x.get('enable_lora') else 'off'})"
            ),
        })

    for (st, pid, mname), cnt in sorted(loads_by_inv_model.items()):
        if cnt >= 2:
            sub_s = round(
                sum(
                    max(0.0, _safe_float(x.get("elapsed_s")))
                    for x in vllm_loads
                    if str(x.get("stage") or "unknown") == st
                    and _safe_int(x.get("pid"), 0) == pid
                    and str(x.get("model_name") or x.get("model") or "?") == mname
                ),
                2,
            )
            hotspots.append({
                "severity": "HOTSPOT" if cnt >= 3 or sub_s >= 180.0 else "WARN",
                "code": "redundant_vllm_reload",
                "stage": st,
                "subject": mname,
                "elapsed_s": sub_s,
                "share_pct": round((sub_s / denom) * 100.0, 1) if total_wall_s > 0 else 0.0,
                "detail": f"{mname} loaded {cnt}x in one '{st}' invocation ({format_duration(sub_s)} total load time)",
            })

    for g in sorted(vllm_gens, key=lambda x: -_safe_float(x.get("tail_drain_s")))[:3]:
        td = max(0.0, _safe_float(g.get("tail_drain_s")))
        tpct = max(0.0, _safe_float(g.get("tail_drain_pct")))
        if td >= 60.0 and tpct >= 30.0:
            p50 = _safe_float(g.get("p50_s"))
            mx = _safe_float(g.get("max_s"))
            ratio_s = f", max/p50={mx / p50:.1f}x" if p50 > 0 else ""
            hotspots.append({
                "severity": "HOTSPOT" if td >= 300.0 or tpct >= 50.0 else "WARN",
                "code": "straggler_tail",
                "stage": str(g.get("stage") or "unknown"),
                "subject": str(g.get("label") or g.get("mode") or "vllm_gen"),
                "elapsed_s": round(td, 2),
                "share_pct": round((td / denom) * 100.0, 1) if total_wall_s > 0 else 0.0,
                "detail": (
                    f"{g.get('mode')} batch ({g.get('n_generated')} reqs): {format_duration(td)} "
                    f"({tpct:.0f}% of batch) spent draining final 10% tail "
                    f"(max={format_duration(mx)}, max_tok={g.get('max_tok')}{ratio_s})"
                ),
            })

    for st, gap in sorted(stage_unaccounted.items(), key=lambda kv: -kv[1]):
        st_tot = stage_totals.get(st, 0.0)
        if gap >= 30.0 and st_tot > 0.0 and (gap / st_tot) >= 0.15:
            hotspots.append({
                "severity": "WARN",
                "code": "unaccounted_gap",
                "stage": st,
                "subject": "uninstrumented",
                "elapsed_s": round(gap, 2),
                "share_pct": round((gap / denom) * 100.0, 1) if total_wall_s > 0 else 0.0,
                "detail": (
                    f"stage '{st}' has {format_duration(gap)} ({(gap / st_tot) * 100.0:.0f}% of stage) "
                    f"outside named phases"
                ),
            })

    if remote_gpu_s >= 120.0 and remote_non_cmd_gpu_s >= 60.0 and (remote_non_cmd_gpu_s / remote_gpu_s) >= 0.20:
        hotspots.append({
            "severity": "HOTSPOT" if (remote_non_cmd_gpu_s / remote_gpu_s) >= 0.35 else "WARN",
            "code": "remote_gpu_overhead",
            "stage": "remote",
            "subject": "boot_sync_download",
            "elapsed_s": remote_non_cmd_gpu_s,
            "share_pct": round((remote_non_cmd_gpu_s / remote_gpu_s) * 100.0, 1),
            "detail": (
                f"{format_duration(remote_non_cmd_gpu_s)} ({(remote_non_cmd_gpu_s / remote_gpu_s) * 100.0:.0f}% "
                f"of GPU-billed remote time) spent on boot/sync/download outside the main command"
            ),
        })

    hotspots.sort(key=lambda h: (0 if h["severity"] == "HOTSPOT" else 1, -h["elapsed_s"]))

    return {
        "run_dir": str(run_dir),
        "model": run_state.get("model"),
        "source": "analytics.jsonl" if events else ("timing.json" if timing_files else "empty"),
        "event_count": len(events),
        "timing_file_count": len(timing_files),
        "total_wall_s": total_wall_s,
        "hourly_rate": eff_rate,
        "est_cost_usd": est_cost_usd,
        "stages": [
            {
                "stage": st,
                "elapsed_s": el,
                "share_pct": round((el / denom) * 100.0, 1),
                "unaccounted_s": round(stage_unaccounted.get(st, 0.0), 2),
                **({"est_cost_usd": round((el / 3600.0) * eff_rate, 3)} if eff_rate is not None else {}),
            }
            for st, el in sorted(stage_totals.items(), key=lambda kv: -kv[1])
        ],
        "top_phases": top_phases,
        "vllm": {
            "load_count": len(vllm_loads),
            "total_load_s": total_load_s,
            "cold_autotune_count": len(cold_loads),
            "gen_batches": len(vllm_gens),
            "total_gen_s": total_gen_s,
            "total_out_tokens": total_gen_toks,
            "avg_tok_per_s": round(total_gen_toks / total_gen_s, 1) if total_gen_s > 0 else 0.0,
            "total_loops": total_gen_loops,
            "total_length_hits": total_gen_len_hits,
            "total_tail_drain_s": total_tail_drain_s,
            "tail_drain_pct": round((total_tail_drain_s / total_gen_s) * 100.0, 1) if total_gen_s > 0 else 0.0,
            "loads": vllm_loads,
            "worst_tails": sorted(vllm_gens, key=lambda g: -_safe_float(g.get("tail_drain_s")))[:5],
        },
        "train_breakdowns": train_breakdowns,
        "remote": {
            "gpu_billed_s": remote_gpu_s,
            "cpu_billed_s": remote_cpu_s,
            "non_command_gpu_s": remote_non_cmd_gpu_s,
            "recorded_cost_usd": round(recorded_cost_usd, 3) if recorded_cost_usd > 0 else None,
            "phases": remote_phases,
        },
        "probe_context": probe_events,
        "hotspots": hotspots,
    }


def _signed_delta_str(delta_s: float) -> str:
    if abs(delta_s) < 0.05:
        return "0.0s"
    sign = "+" if delta_s > 0 else "-"
    return f"{sign}{format_duration(abs(delta_s))}"


def compare_runs(before_dir: Path, after_dir: Path, *, hourly_rate: float | None = None) -> dict[str, Any]:
    """Compare timing and bottleneck metrics between two runs (`after - before`)."""
    a = analyze_run(before_dir, hourly_rate=hourly_rate)
    b = analyze_run(after_dir, hourly_rate=hourly_rate)
    a_tot = a["total_wall_s"]
    b_tot = b["total_wall_s"]
    delta_s = round(b_tot - a_tot, 2)
    delta_pct = round(((b_tot - a_tot) / a_tot) * 100.0, 1) if a_tot > 0 else None
    speedup = round(a_tot / b_tot, 2) if (a_tot > 0 and b_tot > 0) else None

    a_stages = {s["stage"]: s["elapsed_s"] for s in a["stages"]}
    b_stages = {s["stage"]: s["elapsed_s"] for s in b["stages"]}
    stage_deltas = []
    for st in sorted(set(a_stages) | set(b_stages)):
        sa, sb = a_stages.get(st, 0.0), b_stages.get(st, 0.0)
        ds = round(sb - sa, 2)
        dp = round(((sb - sa) / sa) * 100.0, 1) if sa > 0 else None
        stage_deltas.append({"stage": st, "before_s": sa, "after_s": sb, "delta_s": ds, "delta_pct": dp})
    stage_deltas.sort(key=lambda r: r["delta_s"])

    a_ph = {(p["stage"], p["phase"]): p["elapsed_s"] for p in a["top_phases"]}
    b_ph = {(p["stage"], p["phase"]): p["elapsed_s"] for p in b["top_phases"]}
    phase_deltas = []
    for key in set(a_ph) | set(b_ph):
        pa, pb = a_ph.get(key, 0.0), b_ph.get(key, 0.0)
        ds = round(pb - pa, 2)
        if abs(ds) < 1.0:
            continue
        dp = round(((pb - pa) / pa) * 100.0, 1) if pa > 0 else None
        phase_deltas.append({
            "stage": key[0],
            "phase": key[1],
            "before_s": pa,
            "after_s": pb,
            "delta_s": ds,
            "delta_pct": dp,
        })
    phase_deltas.sort(key=lambda r: -abs(r["delta_s"]))

    cost_delta = None
    if a.get("est_cost_usd") is not None and b.get("est_cost_usd") is not None:
        cost_delta = round(b["est_cost_usd"] - a["est_cost_usd"], 3)

    return {
        "before_dir": str(before_dir),
        "after_dir": str(after_dir),
        "before_total_s": a_tot,
        "after_total_s": b_tot,
        "delta_s": delta_s,
        "delta_pct": delta_pct,
        "speedup": speedup,
        "cost_delta_usd": cost_delta,
        "vllm_load_delta_s": round(b["vllm"]["total_load_s"] - a["vllm"]["total_load_s"], 2),
        "vllm_tail_drain_delta_s": round(
            b["vllm"]["total_tail_drain_s"] - a["vllm"]["total_tail_drain_s"], 2
        ),
        "stage_deltas": stage_deltas,
        "phase_deltas": phase_deltas[:20],
        "before_hotspots": a["hotspots"],
        "after_hotspots": b["hotspots"],
    }


def format_profile_report(data: dict[str, Any], *, top_n: int = 15) -> str:
    """Render a concise, actionable CLI timing & bottleneck report."""
    lines: list[str] = []
    title = f"Profile: {data['run_dir']}"
    if data.get("model"):
        title += f" ({Path(str(data['model'])).name})"
    lines.append(title)
    cost_s = (
        f" | est=${data['est_cost_usd']:.2f} (@${data['hourly_rate']:.2f}/hr)"
        if data.get("est_cost_usd") is not None and data.get("hourly_rate")
        else (f" | est=${data['est_cost_usd']:.2f}" if data.get("est_cost_usd") is not None else "")
    )
    lines.append(
        f"  Total wall: {format_duration(data['total_wall_s'])} "
        f"(source={data['source']}, events={data['event_count']}, timing_files={data['timing_file_count']}{cost_s})"
    )

    if data["source"] == "empty":
        lines.append("  No analytics.jsonl or timing.json files found yet.")
        return "\n".join(lines)

    if data["hotspots"]:
        lines.append("\nHotspots & flags:")
        for h in data["hotspots"]:
            lines.append(f"  [{h['severity']}] ({h['code']}) {h['detail']}")

    if data["stages"]:
        lines.append("\nStages:")
        for s in data["stages"]:
            gap_s = f"  (unaccounted {format_duration(s['unaccounted_s'])})" if s.get("unaccounted_s", 0) >= 5.0 else ""
            c_s = f"  ${s['est_cost_usd']:.2f}" if s.get("est_cost_usd") is not None else ""
            lines.append(
                f"  {s['stage']:<34} {format_duration(s['elapsed_s']):>8}  {s['share_pct']:5.1f}%{c_s}{gap_s}"
            )

    if data["top_phases"]:
        lines.append(f"\nTop {min(top_n, len(data['top_phases']))} slowest phases:")
        for p in data["top_phases"][:top_n]:
            cnt_s = f" ({p['count']}x)" if p["count"] > 1 else ""
            fail_s = f" [failed={p['failed']}]" if p.get("failed") else ""
            lines.append(
                f"  {p['stage'] + ':' + p['phase']:<42} {format_duration(p['elapsed_s']):>8}  "
                f"{p['share_pct']:5.1f}%{cnt_s}{fail_s}"
            )

    v = data["vllm"]
    if v["load_count"] or v["gen_batches"]:
        lines.append("\nvLLM telemetry:")
        if v["load_count"]:
            lines.append(
                f"  Loads: {v['load_count']} ({format_duration(v['total_load_s'])} total, "
                f"cold_autotune={v['cold_autotune_count']})"
            )
        if v["gen_batches"]:
            lines.append(
                f"  Generation: {v['gen_batches']} batch(es), {format_duration(v['total_gen_s'])}, "
                f"{v['total_out_tokens']:,} tok ({v['avg_tok_per_s']:.0f} tok/s), "
                f"tail_drain={format_duration(v['total_tail_drain_s'])} ({v['tail_drain_pct']:.1f}%), "
                f"loops={v['total_loops']}, length_hits={v['total_length_hits']}"
            )
            for g in v["worst_tails"][:3]:
                if _safe_float(g.get("tail_drain_s")) >= 5.0:
                    lines.append(
                        f"    tail [{g.get('stage') or '?'} / {g.get('label') or g.get('mode')}]: "
                        f"drain={format_duration(_safe_float(g.get('tail_drain_s')))} "
                        f"({_safe_float(g.get('tail_drain_pct')):.0f}%), "
                        f"p50={format_duration(_safe_float(g.get('p50_s')))}, "
                        f"max={format_duration(_safe_float(g.get('max_s')))}, "
                        f"max_tok={g.get('max_tok')}"
                    )

    if data["train_breakdowns"]:
        lines.append("\nTraining step breakdowns (async wall-clock approx):")
        for tb in data["train_breakdowns"]:
            vram_s = (
                f", peak_vram={_safe_float(tb.get('peak_vram_gb')):.1f}GB"
                if tb.get("peak_vram_gb") is not None
                else ""
            )
            gate_tot = _safe_int(tb.get("ckpt_gate_skipped")) + _safe_int(tb.get("ckpt_gate_enabled"))
            gate_s = f", ckpt_skip={_safe_int(tb.get('ckpt_gate_skipped'))}/{gate_tot}" if gate_tot > 0 else ""
            lines.append(
                f"  {tb.get('tag', 'train')}: {tb.get('steps_run')}/{tb.get('total_steps')} steps "
                f"({_safe_float(tb.get('mean_step_s')):.2f}s/step, p90={_safe_float(tb.get('p90_step_s')):.2f}s) | "
                f"ipo={format_duration(_safe_float(tb.get('ipo_s')))}, "
                f"kl={format_duration(_safe_float(tb.get('anchor_kl_s')))}, "
                f"opt+ns={format_duration(_safe_float(tb.get('opt_proj_s')))}, "
                f"save={format_duration(_safe_float(tb.get('ckpt_save_s')))}"
                f"{vram_s}{gate_s}"
            )

    r = data["remote"]
    if r["phases"]:
        rc_s = f", gpu_cost=${r['recorded_cost_usd']:.2f}" if r.get("recorded_cost_usd") is not None else ""
        lines.append(
            f"\nRemote overhead: GPU-billed={format_duration(r['gpu_billed_s'])} "
            f"(non-cmd={format_duration(r['non_command_gpu_s'])}), "
            f"CPU-billed={format_duration(r['cpu_billed_s'])}{rc_s}"
        )

    return "\n".join(lines)


def format_compare_report(cmp_data: dict[str, Any]) -> str:
    """Render a side-by-side before/after timing comparison."""
    lines = [
        f"Compare: {cmp_data['before_dir']}  ->  {cmp_data['after_dir']}",
    ]
    sp_s = f" ({cmp_data['speedup']:.2f}x)" if cmp_data.get("speedup") else ""
    dp_s = f" ({cmp_data['delta_pct']:+.1f}%)" if cmp_data.get("delta_pct") is not None else ""
    cd_s = f" | cost delta=${cmp_data['cost_delta_usd']:+.2f}" if cmp_data.get("cost_delta_usd") is not None else ""
    lines.append(
        f"  Total: {format_duration(cmp_data['before_total_s'])} -> {format_duration(cmp_data['after_total_s'])} "
        f"[{_signed_delta_str(cmp_data['delta_s'])}{dp_s}{sp_s}{cd_s}]"
    )
    if cmp_data["vllm_load_delta_s"] or cmp_data["vllm_tail_drain_delta_s"]:
        lines.append(
            f"  vLLM deltas: loads {_signed_delta_str(cmp_data['vllm_load_delta_s'])} | "
            f"tail_drain {_signed_delta_str(cmp_data['vllm_tail_drain_delta_s'])}"
        )
    if cmp_data["stage_deltas"]:
        lines.append("\nStage deltas:")
        for r in cmp_data["stage_deltas"]:
            pct = f" ({r['delta_pct']:+.1f}%)" if r["delta_pct"] is not None else ""
            lines.append(
                f"  {r['stage']:<34} {format_duration(r['before_s']):>8} -> {format_duration(r['after_s']):>8}  "
                f"{_signed_delta_str(r['delta_s'])}{pct}"
            )
    if cmp_data["phase_deltas"]:
        lines.append("\nLargest phase changes:")
        for r in cmp_data["phase_deltas"][:12]:
            pct = f" ({r['delta_pct']:+.1f}%)" if r["delta_pct"] is not None else ""
            lines.append(
                f"  {r['stage'] + ':' + r['phase']:<42} {format_duration(r['before_s']):>8} -> "
                f"{format_duration(r['after_s']):>8}  {_signed_delta_str(r['delta_s'])}{pct}"
            )
    return "\n".join(lines)


def format_status_timing_snippet(run_dir: Path) -> str | None:
    """Return a compact 1-3 line timing & hotspot summary for `spellbreaker status`."""
    data = analyze_run(run_dir)
    if data["source"] == "empty" or data["total_wall_s"] <= 0.0:
        return None
    parts = [f"wall={format_duration(data['total_wall_s'])}"]
    if data["top_phases"]:
        p0 = data["top_phases"][0]
        parts.append(f"slowest={p0['stage']}:{p0['phase']} ({format_duration(p0['elapsed_s'])}, {p0['share_pct']:.0f}%)")
    if data["vllm"]["load_count"]:
        parts.append(f"vllm_loads={data['vllm']['load_count']} ({format_duration(data['vllm']['total_load_s'])})")
    if data["vllm"]["total_tail_drain_s"] >= 30.0:
        parts.append(f"tail_drain={format_duration(data['vllm']['total_tail_drain_s'])}")
    lines = [f"  Timing: {' | '.join(parts)}"]
    for h in data["hotspots"][:2]:
        lines.append(f"    [{h['severity']}] {h['detail']}")
    return "\n".join(lines)
