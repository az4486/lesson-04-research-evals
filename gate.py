import json
import os
import sys
from pathlib import Path
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langfuse import RegressionError, RunnerContext

from evals.experiment import local_items, run
from research.config import ROOT, RUNS
from research.prompts import ACTIVE
from research.tracing import get_langfuse

THRESHOLDS = ROOT / "thresholds.json"
BASELINE = ROOT / "baseline.json"
TRIALS = int(os.environ.get("GATE_TRIALS", "3"))


def check(summary: dict) -> list[tuple[str, float | None, float | None, str]]:
    """Returns the failures as (metric, value, limit, explanation). Empty = the gate passes."""
    failures = []
    limits = {k: v for k, v in json.loads(THRESHOLDS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    for metric, rule in limits.items():
        value = (summary["metrics"].get(metric) or {}).get("mean")
        if value is None:
            failures.append((metric, None, rule.get("min", rule.get("max")), "missing: no evaluator produced it"))
        elif "min" in rule and value < rule["min"]:
            failures.append((metric, value, rule["min"], f"{value:.3f} < {rule['min']}"))
        elif "max" in rule and value > rule["max"]:
            failures.append((metric, value, rule["max"], f"{value:.3f} > {rule['max']}"))

    if BASELINE.exists():
        base_data = json.loads(BASELINE.read_text(encoding="utf-8"))
        base_tasks = base_data.get("tasks", {})
        actual_map = {item["id"]: bool(item.get("passed")) for item in summary.get("items", [])}
        regressed = []
        for tid, was_passed in base_tasks.items():
            if was_passed:
                if tid not in actual_map:
                    regressed.append(f"{tid} (missing from run)")
                elif not actual_map[tid]:
                    regressed.append(f"{tid} (regressed)")
        if regressed:
            failures.append(("baseline", len(regressed), 0, "baseline regression: " + ", ".join(regressed)))

    return failures


def write_summary(summary: dict, failures: list) -> Path:
    lines = [f"## Research eval gate: prompt {summary['prompt_version']}",
             f"{len(summary['items'])} tasks × {summary['trials']} trials, model {summary['backend']}. "
             + ("**Passed.**" if not failures else f"**Failed: {len(failures)} rule(s).**"), "",
             "| metric | value | limit |", "|---|---|---|"]
    limits = {k: v for k, v in json.loads(THRESHOLDS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    for m, rule in limits.items():
        v = (summary["metrics"].get(m) or {}).get("mean")
        bad = any(f[0] == m for f in failures)
        lim = f"≥ {rule['min']}" if "min" in rule else f"≤ {rule['max']}"
        lines.append(f"| {m} | {'—' if v is None else f'{v:.3f}'}{' ❌' if bad else ''} | {lim} |")
    for f in failures:
        if f[0] == "baseline":
            lines.append(f"\n❌ {f[3]}")
    failed = [i for i in summary["items"] if not i["passed"]]
    if failed:
        lines.append("\nTasks that did not pass: " + ", ".join(
            f"{i['id']} ({'; '.join(v for k, v in i['comments'].items() if k in ('vital_covered', 'must_not_say', 'no_fabrication', 'citations_fetched') and not v.startswith('all cited'))})"
            for i in failed))
    RUNS.mkdir(exist_ok=True)
    path = RUNS / "gate-summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return path


def experiment(context: RunnerContext, prompt_version: str | None = None):
    """The entry point that langfuse/experiment-action calls."""
    version = prompt_version or os.environ.get("PROMPT_VERSION") or ACTIVE
    data = None if context.data is not None else local_items()
    result, summary, _ = run(f"gate-{version}", version, TRIALS, data=data, runner=context)
    failures = check(summary)
    path = write_summary(summary, failures)
    print(path.read_text(encoding="utf-8"))
    if failures:
        metric, value, limit, why = failures[0]
        raise RegressionError(result=result, metric=metric, value=value, threshold=limit,
                              message="; ".join(f"{m}: {w}" for m, _, _, w in failures))
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", help="the version to check (default: PROMPT_VERSION, or ACTIVE in research/prompts.py)")
    ap.add_argument("--approve", action="store_true", help="if the gate passes, save the passing tasks as the baseline")
    a = ap.parse_args()
    version = a.prompt or os.environ.get("PROMPT_VERSION") or ACTIVE
    context = RunnerContext(client=get_langfuse(), data=local_items())
    try:
        experiment(context, version)
    except RegressionError as e:
        print(f"\nGATE FAILED: {e}")
        sys.exit(1)
    print("\nGATE PASSED.")
    if a.approve:
        s = json.loads((RUNS / f"gate-{version}.json").read_text(encoding="utf-8"))
        BASELINE.write_text(json.dumps({"prompt_version": version, "approved_run": s["created"],
                                        "tasks": {i["id"]: i["passed"] for i in s["items"]}},
                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Saved baseline.json: {sum(i['passed'] for i in s['items'])} of {len(s['items'])} tasks passed in "
              f"{version}. Commit it: it is what the next PRs are compared to.")


if __name__ == "__main__":
    main()
