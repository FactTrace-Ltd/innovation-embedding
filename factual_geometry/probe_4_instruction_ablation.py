"""Probe 4: Harrier Instruction-Prefix Ablation.

Compares raw claim string encoding (current production ``EmbedService`` behavior,
``prompt=None``) against verification-aware ``Instruct: ...\\nQuery: `` prefixes on
Probe 1 cases to measure whether prompting ``microsoft/harrier-oss-v1-0.6b`` improves
the factual gap ``g(t)`` without retraining.

Evaluates both:
- **Symmetric prompting**: every claim (source, Consensus, Conflict) encoded with the
  prefix, testing whether the prompt reshapes the embedding metric itself.
- **Asymmetric prompting** (optional): source claims stay raw (matching stored reference
  vectors) while candidate/query claims carry the prefix, exposing any mean-shift penalty
  against fixed ``PCAITQ`` codes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.cpu.fingerprint.pca_itq import PARAMS_PATH, load_params  # noqa: E402
from shared.libs.claim_matcher.settings import TARGET_PROMPT  # noqa: E402

from .encoder import HarrierEncoder, TextEncoder, encode_text_map  # noqa: E402
from .loaders import ClaimGroup, collect_unique_texts, load_claim_groups  # noqa: E402
from .metrics import format_float  # noqa: E402
from .probe_1_factual_gap import (  # noqa: E402
    DEFAULT_FIXTURE,
    STAGE_NAMES,
    Probe1Report,
    run_probe_1,
)


@dataclass(frozen=True)
class PromptCondition:
    """One instruction-prefix ablation condition."""

    name: str
    prompt: str | None
    mode: str = "symmetric"  # "symmetric" | "asymmetric"
    description: str = ""


DEFAULT_PROMPT_CONDITIONS: tuple[PromptCondition, ...] = (
    PromptCondition(
        name="raw_baseline",
        prompt=None,
        mode="symmetric",
        description="Current production EmbedService behavior (no instruction prefix).",
    ),
    PromptCondition(
        name="matcher_target_prompt_sym",
        prompt=TARGET_PROMPT,
        mode="symmetric",
        description="Production claim_matcher TARGET_PROMPT applied symmetrically.",
    ),
    PromptCondition(
        name="factual_equivalence_strict",
        prompt=(
            "Instruct: Represent this scientific claim for strict factual equivalence verification. "
            "Preserve exact numerical values, units, effect direction, statistical significance, "
            "scope qualifiers, causal strength, certainty hedges, and attribution while ignoring "
            "surface paraphrasing and added study context.\nQuery: "
        ),
        mode="symmetric",
        description="Verification-aware prompt emphasizing all 7 factual mutation dimensions.",
    ),
    PromptCondition(
        name="contradiction_sensitive",
        prompt=(
            "Instruct: Encode the exact factual assertions of this scientific finding so that "
            "valid paraphrases stay close while claims with altered numbers, reversed direction, "
            "changed significance, narrowed scope, escalated causality, or changed certainty are "
            "separated.\nQuery: "
        ),
        mode="symmetric",
        description="Contrastive verification prompt targeting minimal factual traps.",
    ),
    PromptCondition(
        name="matcher_target_prompt_asym",
        prompt=TARGET_PROMPT,
        mode="asymmetric",
        description="Asymmetric retrieval mode: source claims raw, candidate claims prompted.",
    ),
)


@dataclass
class Probe4Report:
    """Comparative Probe 1 results across all prompt conditions."""

    conditions: list[PromptCondition]
    reports: dict[str, Probe1Report]
    comparison_rows: list[dict[str, Any]]


def _encode_condition_vectors(
    groups: Sequence[ClaimGroup],
    encoder: TextEncoder,
    condition: PromptCondition,
    raw_cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if condition.prompt is None:
        return dict(raw_cache)

    all_texts = collect_unique_texts(groups)
    if condition.mode == "symmetric":
        return encode_text_map(encoder, all_texts, prompt=condition.prompt)
    if condition.mode == "asymmetric":
        source_texts = {g.source_text for g in groups}
        cand_texts = [t for t in all_texts if t not in source_texts]
        prompted_cands = encode_text_map(encoder, cand_texts, prompt=condition.prompt)
        merged = dict(raw_cache)
        merged.update(prompted_cands)
        return merged
    raise ValueError(f"Unsupported prompt condition mode: {condition.mode!r}")


def run_probe_4(
    groups: Sequence[ClaimGroup],
    *,
    encoder: TextEncoder | None = None,
    conditions: Sequence[PromptCondition] = DEFAULT_PROMPT_CONDITIONS,
    params: tuple[np.ndarray, np.ndarray] | None = None,
    params_path: str | Path = PARAMS_PATH,
    p_in: float = 90.0,
    p_out: float = 10.0,
) -> Probe4Report:
    """Run Probe 4 instruction-prefix ablation across ``conditions``."""
    enc = encoder if encoder is not None else HarrierEncoder()
    loaded_params = params if params is not None else load_params(Path(params_path))

    all_texts = collect_unique_texts(groups)
    raw_cache = encode_text_map(enc, all_texts, prompt=None)

    reports: dict[str, Probe1Report] = {}
    for cond in conditions:
        vec_map = _encode_condition_vectors(groups, enc, cond, raw_cache)
        reports[cond.name] = run_probe_1(
            groups,
            vectors_by_text=vec_map,
            params=loaded_params,
            p_in=p_in,
            p_out=p_out,
        )

    # Identify baseline (first condition with prompt=None, else first condition)
    baseline_name = next(
        (c.name for c in conditions if c.prompt is None),
        conditions[0].name,
    )
    baseline_rep = reports[baseline_name]

    comparison_rows: list[dict[str, Any]] = []
    for cond in conditions:
        rep = reports[cond.name]
        for st in STAGE_NAMES:
            for subset in ("all", "surface", "context"):
                m = rep.stage_summary[st][subset]
                base_m = baseline_rep.stage_summary[st][subset]
                comparison_rows.append(
                    {
                        "condition": cond.name,
                        "mode": cond.mode,
                        "stage": st,
                        "consensus_subset": subset,
                        "n_claims": m["n_claims"],
                        "separable_rate": m["separable_rate"],
                        "mean_r_in": m["mean_r_in"],
                        "mean_r_star": m["mean_r_star"],
                        "mean_gap": m["mean_gap"],
                        "median_gap": m["median_gap"],
                        "mean_robust_gap": m["mean_robust_gap"],
                        "delta_mean_gap_vs_baseline": float(m["mean_gap"])
                        - float(base_m["mean_gap"]),
                        "delta_sep_rate_vs_baseline": float(m["separable_rate"])
                        - float(base_m["separable_rate"]),
                    }
                )

    return Probe4Report(
        conditions=list(conditions),
        reports=reports,
        comparison_rows=comparison_rows,
    )


def render_probe_4_markdown(report: Probe4Report) -> str:
    """Render Probe 4 instruction-prefix comparison as Markdown."""
    lines: list[str] = [
        "# Probe 4: Harrier Instruction-Prefix Ablation",
        "",
        "## 1. Conditions Evaluated",
        "",
    ]
    for cond in report.conditions:
        prompt_preview = (
            "(none - raw string)" if cond.prompt is None else repr(cond.prompt[:90] + ("..." if len(cond.prompt) > 90 else ""))
        )
        lines.append(f"- `{cond.name}` ({cond.mode}): {cond.description} Prompt: `{prompt_preview}`")

    lines += [
        "",
        "## 2. Raw Harrier 1024d Comparison (All vs. Surface vs. Context)",
        "",
        "| Condition | Mode | Subset | Sep Rate | Mean r_in | Mean r* | Mean g(t) | Delta g vs Raw | Mean Robust g |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.comparison_rows:
        if row["stage"] != STAGE_NAMES[0]:
            continue
        lines.append(
            f"| `{row['condition']}` | {row['mode']} | {row['consensus_subset']} | "
            f"{format_float(float(row['separable_rate']), 3)} | "
            f"{format_float(float(row['mean_r_in']))} | "
            f"{format_float(float(row['mean_r_star']))} | "
            f"{format_float(float(row['mean_gap']))} | "
            f"{format_float(float(row['delta_mean_gap_vs_baseline']))} | "
            f"{format_float(float(row['mean_robust_gap']))} |"
        )

    lines += [
        "",
        "## 3. Impact on Fixed Production 256-bit PCA-ITQ (All Consensus)",
        "",
        "| Condition | Mode | Sep Rate | Mean r_in | Mean r* | Mean g(t) | Delta g vs Raw |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.comparison_rows:
        if row["stage"] != STAGE_NAMES[2] or row["consensus_subset"] != "all":
            continue
        lines.append(
            f"| `{row['condition']}` | {row['mode']} | "
            f"{format_float(float(row['separable_rate']), 3)} | "
            f"{format_float(float(row['mean_r_in']))} | "
            f"{format_float(float(row['mean_r_star']))} | "
            f"{format_float(float(row['mean_gap']))} | "
            f"{format_float(float(row['delta_mean_gap_vs_baseline']))} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_probe_4_outputs(report: Probe4Report, out_dir: str | Path) -> dict[str, Path]:
    """Write comparative CSV and Markdown summary for Probe 4."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "probe_4_ablation_comparison.csv"
    if report.comparison_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.comparison_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report.comparison_rows)

    md_path = out / "probe_4_report.md"
    md_path.write_text(render_probe_4_markdown(report), encoding="utf-8")
    return {"comparison_csv": csv_path, "report_md": md_path}


def _load_prompts_file(path: str | Path) -> list[PromptCondition]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["conditions"] if isinstance(raw, dict) and "conditions" in raw else raw
    return [
        PromptCondition(
            name=str(item["name"]),
            prompt=item.get("prompt"),
            mode=str(item.get("mode", "symmetric")),
            description=str(item.get("description", "")),
        )
        for item in items
    ]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=str(DEFAULT_FIXTURE))
    p.add_argument(
        "--format",
        default="auto",
        choices=("auto", "curated", "pilot_csv", "jsonl", "class4"),
    )
    p.add_argument("--max-groups", type=int, default=None)
    p.add_argument(
        "--prompts-file",
        default=None,
        help="Optional JSON file overriding DEFAULT_PROMPT_CONDITIONS.",
    )
    p.add_argument("--params", default=str(PARAMS_PATH))
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cache-dir", default=None)
    p.add_argument(
        "--output-dir",
        default="experiments/factual_geometry/results/probe_4",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    groups = load_claim_groups(args.dataset, dataset_format=args.format, max_groups=args.max_groups)
    conditions = (
        _load_prompts_file(args.prompts_file)
        if args.prompts_file
        else list(DEFAULT_PROMPT_CONDITIONS)
    )
    encoder = HarrierEncoder(
        device=args.device,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
    )
    report = run_probe_4(groups, encoder=encoder, conditions=conditions, params_path=args.params)
    paths = write_probe_4_outputs(report, args.output_dir)
    print(render_probe_4_markdown(report))
    print(f"Saved Probe 4 artifacts to: {paths['report_md'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
