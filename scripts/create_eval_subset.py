"""Create a reproducible stratified evaluation subset from bronze_dataset.json.

Balances:
- In-domain chronic-care cases (covered_guideline_domains non-empty)
- DDI-positive out-of-domain cases (expected_ddi non-empty)
- DDI-negative out-of-domain cases (tests false-positive DDI & guideline abstention)

Usage:
    uv run python -m scripts.create_eval_subset --size 400 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def build_stratified_subset(
    source_path: Path,
    output_path: Path,
    in_domain_n: int = 150,
    ddi_pos_ood_n: int = 150,
    ddi_neg_ood_n: int = 100,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    data = json.loads(source_path.read_text(encoding="utf-8"))

    in_domain = [r for r in data if r["expected_output"].get("covered_guideline_domains")]
    ddi_pos_ood = [
        r
        for r in data
        if not r["expected_output"].get("covered_guideline_domains")
        and r["expected_output"].get("expected_ddi")
    ]
    ddi_neg_ood = [
        r
        for r in data
        if not r["expected_output"].get("covered_guideline_domains")
        and not r["expected_output"].get("expected_ddi")
    ]

    rng.shuffle(in_domain)
    rng.shuffle(ddi_pos_ood)
    rng.shuffle(ddi_neg_ood)

    selected = (
        in_domain[: min(in_domain_n, len(in_domain))]
        + ddi_pos_ood[: min(ddi_pos_ood_n, len(ddi_pos_ood))]
        + ddi_neg_ood[: min(ddi_neg_ood_n, len(ddi_neg_ood))]
    )
    selected.sort(key=lambda r: r["case_id"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Created stratified subset: {len(selected)} cases -> {output_path}")
    print(f"  In-domain guidelines: {sum(1 for r in selected if r['expected_output'].get('covered_guideline_domains'))}")
    print(f"  DDI-positive total:   {sum(1 for r in selected if r['expected_output'].get('expected_ddi'))}")
    print(f"  DDI-negative total:   {sum(1 for r in selected if not r['expected_output'].get('expected_ddi'))}")
    print(f"  Specialties covered:  {len({r['medical_specialty'] for r in selected})}")
    print(f"  Complexity counts:    {dict(Counter(r['expected_output']['note_complexity'] for r in selected))}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified Bronze evaluation subset")
    parser.add_argument("--source", type=str, default="data/test_cases/bronze_dataset.json")
    parser.add_argument("--output", type=str, default="data/test_cases/bronze_eval_400.json")
    parser.add_argument("--in-domain", type=int, default=150)
    parser.add_argument("--ddi-pos-ood", type=int, default=150)
    parser.add_argument("--ddi-neg-ood", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_stratified_subset(
        source_path=Path(args.source),
        output_path=Path(args.output),
        in_domain_n=args.in_domain,
        ddi_pos_ood_n=args.ddi_pos_ood,
        ddi_neg_ood_n=args.ddi_neg_ood,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
