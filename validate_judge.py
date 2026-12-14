"""Step 3c: how good is the groundedness judge? Compares it, and a simple check in code, to YOUR labels.

    python validate_judge.py

1. Open evals/labels.csv (Excel, or VS Code). Each row: a claim the agent wrote, the cited document, and an
   excerpt from it. Read the excerpt and fill in human_label: SUPPORTED if the excerpt says what the claim says
   (numbers and conditions included), otherwise NOT_SUPPORTED. Write a word in notes if it was a hard call.
2. Run this script. It runs the judge on every labeled row and prints:
   TPR  of the claims you marked NOT_SUPPORTED, how many the judge caught (a missed one = a bad citation that passes)
   TNR  of the claims you marked SUPPORTED, how many the judge passed (a miss = a false alarm)
   and the same two numbers for a check in code (numbers match + enough shared words), for comparison.
   Then the rows where the judge and you disagree: read them, they are the interesting part.

The judge counts as "passed" only on SUPPORTED. PARTIAL, NOT_SUPPORTED and CANNOT_TELL are all "failed".
"""
import csv
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.judges import judge_claim  # noqa: E402
from research.config import JUDGE_MODEL, LLM_BACKEND, ROOT  # noqa: E402
from research.corpus import tokens  # noqa: E402

LABELS = ROOT / "evals" / "labels.csv"
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def code_check(claim: str, excerpt: str) -> bool:
    """The cheap alternative: every number in the claim appears in the excerpt, and half the words are shared."""
    nums = {n.replace(",", "") for n in NUM.findall(claim)}
    have = {n.replace(",", "") for n in NUM.findall(excerpt)}
    words = set(tokens(claim))
    return nums <= have and len(words & set(tokens(excerpt))) >= 0.5 * max(len(words), 1)


def rates(pairs: list[tuple[bool, bool]]) -> tuple[float | None, float | None]:
    """pairs of (human says supported, checker says supported) -> (TPR, TNR), where "positive" = a failure."""
    fails = [c for h, c in pairs if not h]
    goods = [c for h, c in pairs if h]
    tpr = sum(not c for c in fails) / len(fails) if fails else None
    tnr = sum(c for c in goods) / len(goods) if goods else None
    return tpr, tnr


def pct(x) -> str:
    return "  n/a" if x is None else f"{x:5.0%}"


def main() -> None:
    with open(LABELS, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if r["human_label"].strip().upper() in ("SUPPORTED", "NOT_SUPPORTED")]
    bad = [r["id"] for r in rows if r["human_label"].strip() and r not in labeled]
    if bad:
        print(f"Unknown labels in rows {', '.join(bad)}: use SUPPORTED or NOT_SUPPORTED.")
    if not labeled:
        sys.exit("No labels yet: fill in the human_label column in evals/labels.csv first.")
    print(f"{len(labeled)} of {len(rows)} rows labeled. Judge: {JUDGE_MODEL if LLM_BACKEND == 'anthropic' else 'simulated'}.\n")

    judge_pairs, code_pairs, disagree = [], [], []
    for r in labeled:
        human = r["human_label"].strip().upper() == "SUPPORTED"
        v = judge_claim(r["claim"], r["excerpt"], r["doc_id"])
        judge = v["verdict"] == "SUPPORTED"
        code = code_check(r["claim"], r["excerpt"])
        judge_pairs.append((human, judge))
        code_pairs.append((human, code))
        if judge != human:
            disagree.append((r, v, code))

    n_fail = sum(not h for h, _ in judge_pairs)
    print(f"{'':10} {'TPR (failures caught)':>22} {'TNR (good ones passed)':>24}")
    for name, pairs in (("judge", judge_pairs), ("code", code_pairs)):
        tpr, tnr = rates(pairs)
        print(f"{name:10} {pct(tpr):>22} {pct(tnr):>24}")
    print(f"\n({n_fail} rows you marked NOT_SUPPORTED, {len(labeled) - n_fail} SUPPORTED.)")

    if disagree:
        print(f"\nWhere the judge and you disagree ({len(disagree)}):")
        for r, v, code in disagree:
            print(f"  {r['id']}  you: {r['human_label'].strip().upper():13}  judge: {v['verdict']:13}  code: "
                  f"{'SUPPORTED' if code else 'NOT_SUPPORTED'}")
            print(f"       claim:   {r['claim'][:110]}")
            print(f"       excerpt: {r['excerpt'].splitlines()[0][:110] if r['excerpt'] else '(empty)'}")
    print("\nIn the report: the table above, and for two disagreements, who was right and why.")


if __name__ == "__main__":
    main()
