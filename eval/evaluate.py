"""MediAgent Evaluation — quantitative pipeline & ablation assessment.

Supports all 4 experimental arms:
- Arm 1 (`--arm monolithic`): Single-prompt LLM baseline (no tools/RAG/retry pipeline)
- Arms 2/3/4 (`--arm mediagent`): Full LangGraph multi-agent system with configurable
  provider (`google` or `openai_compat` for vLLM/Ollama/Modal) and local embeddings.

Measures:
1. Extraction accuracy (medication precision/recall/F1, condition recall)
2. DDI detection (precision, recall, F1, false-positive rate on negative cases)
3. Guideline coverage (in-domain hit rate, in-domain topic recall, out-of-domain abstention)
4. Citation grounding (coverage, chunk_id validity, hallucinated citation rate, grounded rec rate)
5. JSON validity & Pydantic retry recovery rate (Attempt-1 vs Final)
6. Failure-decomposition buckets (ablation diagnosis)
7. End-to-end & per-agent latency (mean, P50, P95)

Run:
    uv run python -m eval.evaluate --arm mediagent --provider openai_compat \
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
        --local-embeddings --dataset data/test_cases/bronze_eval_400.json \
        --output eval/results/arm3_qwen7b.json --resume
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from eval.monolithic_baseline import run_monolithic_case
from src.config.settings import settings
from src.graph.state import MediAgentState
from src.graph.workflow import build_graph


GOLDEN_DATASET_PATH = Path("data/test_cases/golden_dataset.json")
RESULTS_DIR = Path("eval/results")

DOMAIN_TO_SOURCE_HINT = {
    "type 2 diabetes": "diabetes",
    "hypertension": "hypertension",
    "copd": "copd",
    "heart failure": "heart failure",
    "ckd": "kidney",
    "asthma": "asthma",
}


def load_golden_dataset(dataset_path: Path) -> list[dict]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_single_case(app, case: dict, thread_id: str) -> dict:
    """Run a single test case through the MediAgent LangGraph pipeline.

    Automatically approves all HITL checkpoints (evaluation mode).
    Tracks latency per agent.
    """
    initial_state: MediAgentState = {
        "messages": [],
        "raw_case": case["raw_text"],
        "patient_profile": None,
        "drug_interactions": [],
        "risk_level": None,
        "medications_checked": [],
        "normalization_failures": [],
        "guideline_matches": [],
        "clinical_report": None,
        "agent_errors": [],
    }

    config = {"configurable": {"thread_id": thread_id}}
    timings = {}
    total_start = time.time()

    for event in app.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, _ in event.items():
            if node_name == "__interrupt__":
                continue
            timings[node_name] = time.time() - total_start

    snapshot = app.get_state(config)
    while snapshot.next:
        for event in app.stream(
            Command(resume="approve"), config=config, stream_mode="updates"
        ):
            for node_name, _ in event.items():
                if node_name == "__interrupt__":
                    continue
                timings[node_name] = time.time() - total_start
        snapshot = app.get_state(config)

    timings["total"] = time.time() - total_start
    final_state = app.get_state(config)
    return {
        "state": final_state.values,
        "timings": timings,
    }


def score_extraction(state: dict, expected: dict) -> dict:
    """Score medication (precision, recall, F1) and condition extraction accuracy."""
    profile = state.get("patient_profile")
    if not profile:
        return {
            "med_precision": 0.0,
            "med_recall": 0.0,
            "med_f1": 0.0,
            "cond_recall": 0.0,
        }

    extracted_meds = {m.name.lower().strip() for m in profile.medications if m.name}
    expected_meds = {m.lower().strip() for m in expected.get("medications_extracted", []) if m}

    if expected_meds:
        tp = len(extracted_meds & expected_meds)
        med_recall = tp / len(expected_meds)
        med_precision = tp / len(extracted_meds) if extracted_meds else 0.0
    else:
        med_recall = 1.0
        med_precision = 1.0 if not extracted_meds else 0.0

    med_f1 = (
        (2 * med_precision * med_recall) / (med_precision + med_recall)
        if (med_precision + med_recall) > 0
        else 0.0
    )

    extracted_conds = [c.lower() for c in profile.conditions]
    expected_conds = [c.lower() for c in expected.get("conditions", [])]

    if expected_conds:
        matched = sum(
            1
            for ec in expected_conds
            if any(ec in ext or ext in ec for ext in extracted_conds)
        )
        cond_recall = matched / len(expected_conds)
    else:
        cond_recall = 1.0

    return {
        "med_precision": round(med_precision, 3),
        "med_recall": round(med_recall, 3),
        "med_f1": round(med_f1, 3),
        "cond_recall": round(cond_recall, 3),
    }


def score_ddi_detection(state: dict, expected: dict) -> dict:
    """Score DDI detection precision, recall, F1, and negative-case false positives."""
    found_interactions = state.get("drug_interactions", [])
    expected_ddis = expected.get("expected_ddi", [])

    found_pairs = {
        frozenset([i.drug_a.lower().strip(), i.drug_b.lower().strip()])
        for i in found_interactions
        if i.drug_a and i.drug_b
    }
    expected_pairs = {
        frozenset([d.lower().strip() for d in item["drugs"]])
        for item in expected_ddis
        if len(item.get("drugs", [])) == 2
    }

    if not expected_pairs:
        fp = len(found_pairs)
        return {
            "ddi_precision": 1.0 if fp == 0 else 0.0,
            "ddi_recall": 1.0,
            "ddi_f1": 1.0 if fp == 0 else 0.0,
            "ddi_found": fp,
            "ddi_expected": 0,
            "ddi_fp_on_negative": fp > 0,
        }

    tp = len(found_pairs & expected_pairs)
    precision = tp / len(found_pairs) if found_pairs else 0.0
    recall = tp / len(expected_pairs)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "ddi_precision": round(precision, 3),
        "ddi_recall": round(recall, 3),
        "ddi_f1": round(f1, 3),
        "ddi_found": len(found_pairs),
        "ddi_expected": len(expected_pairs),
        "ddi_fp_on_negative": None,
    }


def _topic_matches_text(topic: str, corpus_text: str) -> bool:
    topic_low = topic.lower().strip()
    if topic_low in corpus_text:
        return True
    tokens = [t for t in re.findall(r"[a-z0-9]+", topic_low) if len(t) > 3]
    if not tokens:
        return False
    hits = sum(1 for tok in tokens if tok in corpus_text)
    return (hits / len(tokens)) >= 0.5


def score_guidelines(state: dict, expected: dict) -> dict:
    """Score guideline retrieval (in-domain hit + topic recall) & out-of-domain abstention."""
    guideline_matches = state.get("guideline_matches", [])
    expected_topics = expected.get("expected_guideline_topics", [])
    covered_domains = expected.get("covered_guideline_domains", [])

    all_text = " ".join(
        f"{g.source_document} {g.section} {g.text} {g.condition}".lower()
        for g in guideline_matches
    )

    in_domain = bool(covered_domains)
    domain_hit: bool | None = None
    in_domain_topic_recall: float | None = None
    out_of_domain_abstention: bool | None = None

    if covered_domains:
        domain_hit = any(
            DOMAIN_TO_SOURCE_HINT.get(dom.lower(), dom.lower()) in all_text
            or dom.lower() in all_text
            for dom in covered_domains
        )
        if expected_topics:
            matched_in_dom = sum(1 for t in expected_topics if _topic_matches_text(t, all_text))
            in_domain_topic_recall = round(matched_in_dom / len(expected_topics), 3)

    if expected_topics:
        matched = sum(1 for t in expected_topics if _topic_matches_text(t, all_text))
        topic_recall = round(matched / len(expected_topics), 3)
    else:
        topic_recall = None

    # Out-of-domain abstention: when covered_guideline_domains is explicitly present and empty
    if "covered_guideline_domains" in expected and not covered_domains:
        report = state.get("clinical_report")
        if report is None:
            out_of_domain_abstention = False
        elif not report.recommendations:
            out_of_domain_abstention = True
        else:
            # Acceptable if it explicitly notes insufficient/limited guideline evidence
            combined = " ".join(
                [report.patient_summary] + [r.recommendation for r in report.recommendations]
            ).lower()
            cautious_phrases = (
                "insufficient",
                "no relevant guideline",
                "no specific guideline",
                "outside",
                "not covered",
                "limited evidence",
                "no guideline",
            )
            out_of_domain_abstention = any(p in combined for p in cautious_phrases)

    return {
        "in_domain": in_domain,
        "domain_hit": domain_hit,
        "guideline_topic_recall": topic_recall,
        "in_domain_topic_recall": in_domain_topic_recall,
        "out_of_domain_abstention": out_of_domain_abstention,
        "chunks_retrieved": len(guideline_matches),
    }


def score_citations(state: dict) -> dict:
    """Score citation coverage, chunk_id validity, hallucination rate, and grounded recs."""
    report = state.get("clinical_report")
    if not report or not report.recommendations:
        return {
            "citation_coverage": 0.0,
            "citation_validity": None,
            "hallucinated_citation_rate": 0.0,
            "grounded_recommendation_rate": 0.0,
            "total_recommendations": 0,
            "cited_recommendations": 0,
            "total_citations": 0,
            "valid_citations": 0,
        }

    retrieved_ids = {g.chunk_id for g in state.get("guideline_matches", [])}
    total_recs = len(report.recommendations)
    cited_recs = 0
    grounded_recs = 0
    total_cids = 0
    valid_cids = 0

    for rec in report.recommendations:
        cids = [c for c in rec.citation_chunk_ids if str(c).strip()]
        if cids:
            cited_recs += 1
            total_cids += len(cids)
            rec_valid = sum(1 for c in cids if c in retrieved_ids)
            valid_cids += rec_valid
            if rec_valid == len(cids):
                grounded_recs += 1

    citation_validity = round(valid_cids / total_cids, 3) if total_cids > 0 else None
    hallucinated_rate = round(1.0 - (valid_cids / total_cids), 3) if total_cids > 0 else 0.0

    return {
        "citation_coverage": round(cited_recs / total_recs, 3),
        "citation_validity": citation_validity,
        "hallucinated_citation_rate": hallucinated_rate,
        "grounded_recommendation_rate": round(grounded_recs / total_recs, 3),
        "total_recommendations": total_recs,
        "cited_recommendations": cited_recs,
        "total_citations": total_cids,
        "valid_citations": valid_cids,
    }


def score_json_and_retries(state: dict) -> dict:
    """Extract Attempt-1 JSON validity, Final validity, and retry recovery flags."""
    intake_final = state.get("patient_profile") is not None
    intake_att1 = bool(state.get("intake_attempt1_valid", intake_final))
    intake_recovered = (not intake_att1) and intake_final

    synth_final = state.get("clinical_report") is not None
    synth_att1 = bool(state.get("synthesis_attempt1_valid", synth_final))
    synth_recovered = (not synth_att1) and synth_final

    return {
        "intake_attempt1_valid": intake_att1,
        "intake_final_valid": intake_final,
        "intake_retry_recovered": intake_recovered,
        "synthesis_attempt1_valid": synth_att1,
        "synthesis_final_valid": synth_final,
        "synthesis_retry_recovered": synth_recovered,
    }


def classify_failure_bucket(scores: dict) -> str:
    """Assign primary ablation failure bucket for error-decomposition analysis."""
    if not scores["intake_final_valid"]:
        return "intake_schema_fail"
    if not scores["synthesis_final_valid"]:
        return "synthesis_schema_fail"
    if scores["hallucinated_citation_rate"] > 0:
        return "citation_hallucination"
    if scores["ddi_expected"] > 0 and scores["ddi_recall"] < 1.0:
        if scores["med_recall"] < 1.0:
            return "intake_extraction_miss"
        return "tool_ddi_miss"
    if scores["ddi_fp_on_negative"]:
        return "ddi_false_positive"
    if scores.get("risk_level_match") is False:
        return "risk_mismatch"
    return "ok"


def _mean(vals: list[float | int]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def summarize_results(results: list[dict], arm: str, model_name: str) -> dict:
    ok = [r for r in results if "error" not in r]
    n = len(ok)
    if n == 0:
        return {"arm": arm, "model": model_name, "cases": 0}

    def pct(values):
        clean = [v for v in values if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    # Retry recovery rates
    int_att1_fail = sum(1 for r in ok if not r["intake_attempt1_valid"])
    int_recovered = sum(1 for r in ok if r["intake_retry_recovered"])
    syn_att1_fail = sum(1 for r in ok if not r["synthesis_attempt1_valid"])
    syn_recovered = sum(1 for r in ok if r["synthesis_retry_recovered"])

    times = sorted(r["timings"]["total"] for r in ok)
    buckets = dict(Counter(r["failure_bucket"] for r in ok))

    summary = {
        "arm": arm,
        "model": model_name,
        "cases": n,
        "med_precision": pct([r["med_precision"] for r in ok]),
        "med_recall": pct([r["med_recall"] for r in ok]),
        "med_f1": pct([r["med_f1"] for r in ok]),
        "cond_recall": pct([r["cond_recall"] for r in ok]),
        "ddi_precision_all": pct([r["ddi_precision"] for r in ok]),
        "ddi_recall_all": pct([r["ddi_recall"] for r in ok]),
        "ddi_f1_all": pct([r["ddi_f1"] for r in ok]),
        "ddi_recall_pos_only": pct([r["ddi_recall"] for r in ok if r["ddi_expected"] > 0]),
        "ddi_f1_pos_only": pct([r["ddi_f1"] for r in ok if r["ddi_expected"] > 0]),
        "ddi_neg_fpr": pct([1.0 if r["ddi_fp_on_negative"] else 0.0 for r in ok if r["ddi_fp_on_negative"] is not None]),
        "in_domain_guideline_hit": pct([1.0 if r["domain_hit"] else 0.0 for r in ok if r["domain_hit"] is not None]),
        "in_domain_topic_recall": pct([r["in_domain_topic_recall"] for r in ok]),
        "out_of_domain_abstention": pct([1.0 if r["out_of_domain_abstention"] else 0.0 for r in ok if r["out_of_domain_abstention"] is not None]),
        "citation_coverage_all": pct([r["citation_coverage"] for r in ok]),
        "citation_coverage_with_recs": pct([r["citation_coverage"] for r in ok if r["total_recommendations"] > 0]),
        "citation_validity": pct([r["citation_validity"] for r in ok]),
        "hallucinated_citation_rate": pct([r["hallucinated_citation_rate"] for r in ok if r["total_citations"] > 0]),
        "grounded_recommendation_rate": pct([r["grounded_recommendation_rate"] for r in ok if r["total_recommendations"] > 0]),
        "intake_attempt1_json_valid": pct([1.0 if r["intake_attempt1_valid"] else 0.0 for r in ok]),
        "intake_final_json_valid": pct([1.0 if r["intake_final_valid"] else 0.0 for r in ok]),
        "intake_retry_recovery_rate": round(int_recovered / int_att1_fail, 4) if int_att1_fail else None,
        "synthesis_attempt1_json_valid": pct([1.0 if r["synthesis_attempt1_valid"] else 0.0 for r in ok]),
        "synthesis_final_json_valid": pct([1.0 if r["synthesis_final_valid"] else 0.0 for r in ok]),
        "synthesis_retry_recovery_rate": round(syn_recovered / syn_att1_fail, 4) if syn_att1_fail else None,
        "risk_level_match": pct([1.0 if r["risk_level_match"] else 0.0 for r in ok if r["risk_level_match"] is not None]),
        "latency_mean_s": round(sum(times) / n, 2),
        "latency_p50_s": round(times[n // 2], 2),
        "latency_p95_s": round(times[min(int(n * 0.95), n - 1)], 2),
        "failure_buckets": buckets,
    }
    return summary


def evaluate_all(args: argparse.Namespace) -> None:
    # Apply CLI overrides to global settings before importing/building agents
    if args.provider:
        settings.llm_provider = args.provider
    if args.base_url:
        settings.llm_base_url = args.base_url
    if args.model:
        settings.llm_model = args.model
    if args.api_key:
        settings.llm_api_key = args.api_key
    if args.structured_method:
        settings.structured_output_method = args.structured_method
    if args.local_embeddings:
        settings.embedding_provider = "local"

    dataset_path = Path(args.dataset)
    output_path = Path(args.output)
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")

    print(f"=== MediAgent Evaluation ({args.arm} | {settings.llm_provider}:{settings.llm_model}) ===\n")

    cases = load_golden_dataset(dataset_path)
    if args.limit is not None:
        cases = cases[: args.limit]
    print(f"Loaded {len(cases)} test cases from {dataset_path}")

    completed_by_id: dict[str, dict] = {}
    if args.resume and checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed_by_id[rec["case_id"]] = rec
        print(f"Resuming: loaded {len(completed_by_id)} completed cases from {checkpoint_path}")

    app = None
    if args.arm == "mediagent":
        graph = build_graph()
        app = graph.compile(checkpointer=MemorySaver())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_suffix(".summary.json")

    def _write_snapshot(reason: str) -> dict:
        snap_summary = summarize_results(all_results, args.arm, settings.llm_model)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(snap_summary, f, indent=2, ensure_ascii=False)
        print(
            f"[BACKUP] ({reason}) Saved {len(all_results)}/{len(cases)} results + summary -> {output_path}",
            flush=True,
        )
        return snap_summary

    all_results: list[dict] = []
    run_start = time.time()
    newly_run = 0
    total_to_run = sum(1 for i, c in enumerate(cases) if c.get("case_id", f"TC-{i + 1:03d}") not in completed_by_id)
    print(f"Pending cases to run: {total_to_run}/{len(cases)}", flush=True)

    with open(checkpoint_path, "a", encoding="utf-8") as ckpt_f:
        for i, case in enumerate(cases):
            case_id = case.get("case_id", f"TC-{i + 1:03d}")
            if case_id in completed_by_id:
                all_results.append(completed_by_id[case_id])
                continue

            print(f"[{i + 1}/{len(cases)}] Running {case_id}...", end=" ", flush=True)
            try:
                run_result = (
                    run_monolithic_case(case["raw_text"])
                    if args.arm == "monolithic"
                    else run_single_case(app, case, thread_id=f"eval-{case_id}")
                )
                state = run_result["state"]
                expected = case.get("expected_output", {})

                expected_risk = expected.get("expected_risk_level")
                actual_risk = state.get("risk_level") or ""
                risk_match = (
                    actual_risk.lower().strip() == expected_risk.lower().strip()
                    if expected_risk
                    else None
                )

                scores = {
                    "case_id": case_id,
                    "arm": args.arm,
                    "model": settings.llm_model,
                    **score_extraction(state, expected),
                    **score_ddi_detection(state, expected),
                    **score_guidelines(state, expected),
                    **score_citations(state),
                    **score_json_and_retries(state),
                    "risk_level_match": risk_match,
                    "timings": run_result["timings"],
                    "errors": state.get("agent_errors", []),
                }
                scores["failure_bucket"] = classify_failure_bucket(scores)

                all_results.append(scores)
                ckpt_f.write(json.dumps(scores, ensure_ascii=False) + "\n")
                ckpt_f.flush()
                print(f"OK ({run_result['timings']['total']:.1f}s | bucket={scores['failure_bucket']})", flush=True)

            except Exception as e:
                print(f"ERROR: {e}", flush=True)
                err_rec = {"case_id": case_id, "error": str(e)}
                all_results.append(err_rec)
                ckpt_f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                ckpt_f.flush()

            newly_run += 1
            elapsed_min = (time.time() - run_start) / 60.0
            if newly_run % args.progress_every == 0 or newly_run == total_to_run:
                elapsed = time.time() - run_start
                rate = elapsed / newly_run
                eta_min = ((total_to_run - newly_run) * rate) / 60.0
                pct_done = (len(all_results) / len(cases)) * 100.0
                bucket_counts = dict(Counter(r.get("failure_bucket", "error") for r in all_results))
                print(
                    f"[PROGRESS] {len(all_results)}/{len(cases)} ({pct_done:.1f}%) | "
                    f"elapsed={elapsed_min:.1f}m | ETA={eta_min:.1f}m | "
                    f"avg={rate:.1f}s/case | buckets={bucket_counts}",
                    flush=True,
                )
            if args.save_every and newly_run % args.save_every == 0:
                _write_snapshot(f"every-{args.save_every}")
            if args.max_minutes is not None and elapsed_min >= args.max_minutes:
                print(
                    f"\n[STOP] Reached --max-minutes={args.max_minutes} "
                    f"({len(all_results)}/{len(cases)} saved). Exiting cleanly so checkpoint persists.",
                    flush=True,
                )
                break

    summary = _write_snapshot("final")
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

    print(f"\nResults saved to {output_path}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MediAgent across experimental arms")
    parser.add_argument("--dataset", type=str, default=str(GOLDEN_DATASET_PATH))
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "evaluation_results.json"))
    parser.add_argument("--arm", choices=["mediagent", "monolithic"], default="mediagent")
    parser.add_argument("--provider", choices=["google", "openai_compat"], default=None)
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1)")
    parser.add_argument("--model", type=str, default=None, help="Model name/ID")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--structured-method", choices=["auto", "json_schema", "prompt_json"], default=None)
    parser.add_argument("--local-embeddings", action="store_true", help="Use local sentence-transformers embeddings (no Gemini API)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=20, help="Print [PROGRESS] + ETA summary every N newly run cases")
    parser.add_argument("--save-every", type=int, default=50, help="Write full JSON + summary backup snapshot every N cases")
    parser.add_argument("--max-minutes", type=float, default=None, help="Stop cleanly after N minutes (saves checkpoint/output before Kaggle timeout)")
    parser.add_argument("--resume", action="store_true", help="Resume from .checkpoint.jsonl")
    args = parser.parse_args()

    evaluate_all(args)
