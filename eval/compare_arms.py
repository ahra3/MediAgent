"""Compare saved evaluation runs across experimental arms (Arms 1, 2, 3, 4).

Usage:
    uv run python -m eval.compare_arms \
        eval/results/arm1_monolithic_qwen7b.summary.json \
        eval/results/arm3_mediagent_qwen7b.summary.json \
        eval/results/arm2_mediagent_qwen1.5b.summary.json \
        eval/results/arm4_mediagent_openbiollm8b.summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = [
    ("Cases", "cases", "int"),
    ("Med F1", "med_f1", "pct"),
    ("Cond Recall", "cond_recall", "pct"),
    ("DDI Precision (All)", "ddi_precision_all", "pct"),
    ("DDI Recall (Pos)", "ddi_recall_pos_only", "pct"),
    ("DDI F1 (Pos)", "ddi_f1_pos_only", "pct"),
    ("DDI Neg FPR", "ddi_neg_fpr", "pct"),
    ("In-Domain Guideline Hit", "in_domain_guideline_hit", "pct"),
    ("In-Domain Topic Recall", "in_domain_topic_recall", "pct"),
    ("OOD Abstention", "out_of_domain_abstention", "pct"),
    ("Citation Coverage", "citation_coverage_with_recs", "pct"),
    ("Citation Validity", "citation_validity", "pct"),
    ("Hallucinated Citations", "hallucinated_citation_rate", "pct"),
    ("Grounded Rec Rate", "grounded_recommendation_rate", "pct"),
    ("Intake Attempt-1 JSON", "intake_attempt1_json_valid", "pct"),
    ("Intake Final JSON", "intake_final_json_valid", "pct"),
    ("Intake Retry Recovery", "intake_retry_recovery_rate", "pct"),
    ("Synth Attempt-1 JSON", "synthesis_attempt1_json_valid", "pct"),
    ("Synth Final JSON", "synthesis_final_valid", "pct"),
    ("Risk Level Match", "risk_level_match", "pct"),
    ("Median Latency (s)", "latency_p50_s", "sec"),
    ("Mean Latency (s)", "latency_mean_s", "sec"),
]


def _fmt(val, kind: str) -> str:
    if val is None:
        return "—"
    if kind == "pct":
        return f"{val:.1%}"
    if kind == "sec":
        return f"{val:.1f}s"
    return str(val)


def build_comparison_markdown(summaries: list[dict]) -> str:
    headers = [f"{s['arm']} ({s['model'].split('/')[-1]})" for s in summaries]
    lines = ["# MediAgent Ablation & Architecture Comparison\n"]

    # Main metrics table
    lines.append("| Metric | " + " | ".join(headers) + " |")
    lines.append("|---|" + "|".join(["---"] * len(headers)) + "|")

    for label, key, kind in METRICS:
        # Handle slight key naming fallback
        row = [label]
        for s in summaries:
            val = s.get(key)
            if val is None and key == "synthesis_final_valid":
                val = s.get("synthesis_final_json_valid")
            row.append(_fmt(val, kind))
        lines.append("| " + " | ".join(row) + " |")

    # Failure decomposition table
    all_buckets = sorted({b for s in summaries for b in s.get("failure_buckets", {}).keys()})
    if all_buckets:
        lines.append("\n## Failure Decomposition (Ablation Buckets)\n")
        lines.append("| Failure Bucket | " + " | ".join(headers) + " |")
        lines.append("|---|" + "|".join(["---"] * len(headers)) + "|")
        for b in all_buckets:
            row = [f"`{b}`"]
            for s in summaries:
                count = s.get("failure_buckets", {}).get(b, 0)
                total = max(1, s.get("cases", 1))
                row.append(f"{count} ({count / total:.1%})")
            lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MediAgent arm summaries")
    parser.add_argument("files", nargs="+", help="Paths to *.summary.json files")
    parser.add_argument("--out", type=str, default="eval/results/comparison_report.md")
    args = parser.parse_args()

    summaries = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    md = build_comparison_markdown(summaries)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved comparison report to {out_path}")


if __name__ == "__main__":
    main()
