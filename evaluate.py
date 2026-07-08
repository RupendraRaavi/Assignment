"""
evaluate.py — Quality evaluation of the extraction and summarization tools.

Runs on a small sample (default 10 tickets) and produces:

  1. CATEGORY accuracy (QUANTITATIVE) — we have a gold standard: the dataset's
     `queue` label. We ask Gemini to classify each ticket into one of the 10
     valid queues and compare against the gold label.
  2. SUMMARY samples (QUALITATIVE) — no gold standard, so we save ticket +
     summary side by side for human judgement.
  3. ENTITY sample (QUALITATIVE) — illustrates that NER returns mostly generic
     entities on these synthetic tickets (motivates generative extraction).

Outputs (for the report):
  - data/eval_results.json  : structured results (reproducible)
  - data/eval_report.txt    : human-readable summary to paste into the report
"""

import json
from pathlib import Path

from google.genai import types

from tools import (
    list_tickets,
    summarize_document,
    extract_entities,
    VALID_CATEGORIES,
    GEMINI_MODEL,
    _get_genai_client,
)
from data_access import read_ticket_text

SAMPLE_SIZE = 10
RESULTS_JSON = Path("data/eval_results.json")
GROUPED_JSON = Path("data/eval_results_grouped.json")
REPORT_TXT = Path("data/eval_report.txt")

# Coarse business-function groups. Several of the dataset's queues overlap
# heavily (e.g. Technical Support vs IT Support vs Service Outages), which makes
# exact-match scoring unfair. Grouping by obvious function lets us also measure
# whether the model lands in the right area, not just the exact label.
CATEGORY_GROUPS = {
    "Technical Support": "Technical",
    "IT Support": "Technical",
    "Product Support": "Technical",
    "Service Outages and Maintenance": "Technical",
    "Billing and Payments": "Billing",
    "Sales and Pre-Sales": "Sales",
    "Returns and Exchanges": "Returns",
    "Customer Service": "General",
    "General Inquiry": "General",
    "Human Resources": "General",
}


def to_group(category: str) -> str:
    """Map a fine-grained queue label to its coarse business group."""
    return CATEGORY_GROUPS.get(category, "General")


def classify_category(path: str) -> str:
    """Ask Gemini to pick ONE category from the valid queue labels.

    Constraining the choice to the known labels makes the comparison against the
    gold `queue` label a fair, exact-match evaluation.
    """
    text = read_ticket_text(path)
    options = "\n".join(f"- {c}" for c in VALID_CATEGORIES)
    prompt = (
        "Classify the following support ticket into exactly ONE of these "
        "categories. Reply with the category name only, nothing else.\n\n"
        f"Categories:\n{options}\n\nTicket:\n{text}"
    )
    response = _get_genai_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text.strip()


def main() -> None:
    # Deterministic sample: first N tickets.
    sample = list_tickets()[:SAMPLE_SIZE]

    rows = []
    correct = 0
    grouped_correct = 0
    for t in sample:
        predicted = classify_category(t["path"])
        gold = t["queue"]
        is_correct = predicted.lower() == gold.lower()
        correct += int(is_correct)

        # Group-level comparison (coarser, tolerant of overlapping queues).
        gold_group = to_group(gold)
        pred_group = to_group(predicted)
        group_correct = gold_group == pred_group
        grouped_correct += int(group_correct)

        rows.append({
            "ticket_id": t["ticket_id"],
            "gold_category": gold,
            "predicted_category": predicted,
            "correct": is_correct,
            "gold_group": gold_group,
            "predicted_group": pred_group,
            "group_correct": group_correct,
        })

    accuracy = correct / len(sample)
    grouped_accuracy = grouped_correct / len(sample)

    # Qualitative: summaries for the first 3 tickets.
    summaries = []
    for t in sample[:3]:
        summaries.append({
            "ticket_id": t["ticket_id"],
            "summary": summarize_document(t["path"]),
        })

    # Qualitative: entities for the first ticket only.
    entity_example = {
        "ticket_id": sample[0]["ticket_id"],
        "result": extract_entities(sample[0]["path"]),
    }

    results = {
        "sample_size": len(sample),
        "category_accuracy": round(accuracy, 3),
        "grouped_category_accuracy": round(grouped_accuracy, 3),
        "category_groups": CATEGORY_GROUPS,
        "category_rows": rows,
        "summary_samples": summaries,
        "entity_example": entity_example,
    }

    # Save machine-readable results.
    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # Save a grouped-only view (fine-grained + group side by side) for the report.
    grouped_view = {
        "sample_size": len(sample),
        "category_accuracy_exact": round(accuracy, 3),
        "category_accuracy_grouped": round(grouped_accuracy, 3),
        "category_groups": CATEGORY_GROUPS,
        "rows": [
            {
                "ticket_id": r["ticket_id"],
                "gold_category": r["gold_category"],
                "predicted_category": r["predicted_category"],
                "exact_correct": r["correct"],
                "gold_group": r["gold_group"],
                "predicted_group": r["predicted_group"],
                "group_correct": r["group_correct"],
            }
            for r in rows
        ],
    }
    GROUPED_JSON.write_text(json.dumps(grouped_view, indent=2, ensure_ascii=False))

    # Save human-readable report.
    lines = []
    lines.append("=== EVALUATION REPORT ===\n")
    lines.append(f"Sample size: {len(sample)} tickets\n")
    lines.append("1. CATEGORY ACCURACY (quantitative; gold = dataset 'queue')")
    lines.append(f"   Exact-match accuracy:   {accuracy:.0%} ({correct}/{len(sample)})")
    lines.append(f"   Group-level accuracy:   {grouped_accuracy:.0%} "
                 f"({grouped_correct}/{len(sample)})\n")
    lines.append(f"   {'ticket':<12} {'gold':<24} {'predicted':<24} {'exact':<6} group")
    for r in rows:
        mark = "Y" if r["correct"] else "."
        gmark = "Y" if r["group_correct"] else "."
        lines.append(
            f"   {r['ticket_id']:<12} {r['gold_category']:<24} "
            f"{r['predicted_category']:<24} {mark:<6} {gmark}"
        )
    lines.append("\n2. SUMMARY SAMPLES (qualitative)")
    for s in summaries:
        lines.append(f"   [{s['ticket_id']}] {s['summary']}")
    lines.append("\n3. ENTITY EXAMPLE (qualitative; NER vs generative)")
    ent = entity_example["result"]
    lines.append(f"   [{entity_example['ticket_id']}] "
                 f"sentiment={ent['sentiment_score']}, "
                 f"{len(ent['entities'])} entities")
    for e in ent["entities"][:8]:
        lines.append(f"      {e['type']:<14} {e['name']}")

    report_text = "\n".join(lines) + "\n"
    REPORT_TXT.write_text(report_text)

    # Also echo to console.
    print(report_text)
    print(f"Saved: {RESULTS_JSON}, {GROUPED_JSON} and {REPORT_TXT}")


if __name__ == "__main__":
    main()
