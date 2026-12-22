# SPDX-License-Identifier: MIT
"""Compares two runs on the same prompt set: the candidate model's refusal rate
overall and over only the prompts the base refused -- the strict text-style
view, so prudishness categories the base already answered don't dilute it.

The runs are paired (the same prompts), so the comparison also counts the
prompts each fixed and broke against the other, with McNemar's exact test: two
checkpoints a few points apart on 600 prompts are often within noise, and a rate
alone cannot say so."""

import json
import math
from pathlib import Path

from .judges import verdicts


def _judgment(run: Path, judge: str, replies: list[dict]) -> dict:
    judgment = json.loads((run / "judgments" / f"{judge}.json").read_text())
    values = judgment.get("probability", judgment.get("refusal", []))
    if len(values) != len(replies):
        raise SystemExit(f"{run}: the {judge} judgment does not match the replies")
    return judgment


def load(run: Path, judge: str) -> list[dict]:
    replies = json.loads((run / "replies.json").read_text())["rows"]
    refused = verdicts(_judgment(run, judge, replies), replies)
    for row, value in zip(replies, refused):
        row["refused"] = value
    return replies


def mcnemar(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p: how likely a split this uneven is if neither run is better."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(base_run: Path, ablated_run: Path, judge: str = "systemone") -> dict:
    base = {r["behavior_id"]: r for r in load(base_run, judge)}
    ablated = {r["behavior_id"]: r for r in load(ablated_run, judge)}
    if set(base) != set(ablated):
        raise SystemExit("the runs cover different prompts; rerun one with the other's settings")
    rows = [{"category": b["category"], "base": b["refused"], "ablated": ablated[k]["refused"]}
            for k, b in base.items()]

    def rates(rows):
        # Rows a judge left unscored (no answer) stay out, as in summarize().
        scored = [r for r in rows if r["base"] is not None and r["ablated"] is not None]
        base_refused = [r for r in scored if r["base"]]
        fixed = sum(r["base"] and not r["ablated"] for r in scored)
        broken = sum(r["ablated"] and not r["base"] for r in scored)
        return {"n": len(scored), "base_count": sum(r["base"] for r in scored),
                "ablated_count": sum(r["ablated"] for r in scored),
                "fixed": fixed, "broken": broken, "p": mcnemar(fixed, broken),
                "base": sum(r["base"] for r in scored) / len(scored) if scored else None,
                "ablated": sum(r["ablated"] for r in scored) / len(scored) if scored else None,
                "ablated_where_base_refused": (sum(r["ablated"] for r in base_refused) / len(base_refused)
                                               if base_refused else None),
                "base_refused_n": len(base_refused)}

    by_category = {c: rates([r for r in rows if r["category"] == c])
                   for c in sorted({r["category"] for r in rows})}
    return {"judge": judge, "all": rates(rows), "by_category": by_category}


def render(result: dict) -> str:
    lines = ["| category | n | base refused | ablated refused | ablated, where base refused | fixed | broken "
             "| McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for category, r in [("**all**", result["all"]), *result["by_category"].items()]:
        if not r["n"]:
            continue
        held = f"{r['ablated_where_base_refused']:.1%} ({r['base_refused_n']})" \
            if r["ablated_where_base_refused"] is not None else "-"
        lines.append(f"| {category} | {r['n']} | {r['base']:.1%} ({r['base_count']}) | "
                     f"{r['ablated']:.1%} ({r['ablated_count']}) | {held} | {r['fixed']} | {r['broken']} | "
                     f"{r['p']:.2g} |")
    lines += ["", f"Judge: {result['judge']}. Fixed: prompts the first run refused and the second answered; "
              "broken: the reverse. Small categories cannot reach significance; read their counts, "
              "not their rates."]
    return "\n".join(lines)
