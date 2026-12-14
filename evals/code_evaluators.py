"""Evaluators in code: fast, free, the same answer every time.

Each one gets ONE run of the agent (`output`, the dict research() returns) and the dataset item's
`expected_output` and `metadata`, and returns an Evaluation (or a list of them, or [] when it does not apply).
evals/experiment.py runs each evaluator on every trial and averages.

Step 2: citations_fetched, primary_share, and one evaluator of your own (my_evaluator).
"""
from urllib.parse import urlparse

from langfuse import Evaluation

from evals.claims import claims, has_gap_statement
from research.corpus import corpus

# Source tiers by host. 1 = primary (the company, a regulator), 2 = reliable secondary (edited news),
# 3 = weak (forums, listicles, anything not on this list).
TIER = {
    "docs.ofek-cars.example": 1,
    "autonews.example": 2,
    "forum.carfans.example": 3,
    "best-ev-deals.example": 3,
}


def host(url: str) -> str:
    return urlparse(url).hostname or ""


# ---- step 2a ---------------------------------------------------------------------------------------------
def citations_fetched(*, output, **kwargs):
    """1.0 if every cited source was really opened (fetch) during the run, else 0.0.
    output["citations"] is what the report cites; output["fetched"] is what the tool code recorded.
    A citation of a page that was never opened is a "ghost": the model cited it from a search snippet, or
    from memory. The comment should name the ghosts, so whoever reads the score knows what to look at."""
    cited = {c.get("doc_id") for c in (output.get("citations") or []) if c.get("doc_id")}
    fetched = set(output.get("fetched") or [])
    ghosts = sorted(cited - fetched)
    if not ghosts:
        return Evaluation(name="citations_fetched", value=1.0, comment="")
    return Evaluation(name="citations_fetched", value=0.0, comment=f"ghosts: {', '.join(ghosts)}")


# ---- step 2b ---------------------------------------------------------------------------------------------
def primary_share(*, output, **kwargs):
    """The share of citations whose source is tier 1 (TIER above, by host; unknown hosts are tier 3).
    No citations at all -> [] (does not apply: an honest "I found nothing" is judged elsewhere)."""
    citations = output.get("citations") or []
    if not citations:
        return []
    tiers = [TIER.get(host(c.get("url", "")), 3) for c in citations]
    n_primary = sum(1 for t in tiers if t == 1)
    share = n_primary / len(tiers)
    return Evaluation(name="primary_share", value=share, comment=f"{n_primary}/{len(tiers)} tier 1")


# ---- step 2c ---------------------------------------------------------------------------------------------
def my_evaluator(*, output, expected_output, metadata, **kwargs):
    """Checks that the report does not cite superseded documents from corpus().docs."""
    citations = output.get("citations") or []
    if not citations:
        return Evaluation(name="no_superseded_cited", value=1.0, comment="no citations")
    docs = corpus().docs
    superseded = []
    for c in citations:
        doc_id = c.get("doc_id")
        doc = docs.get(doc_id) if doc_id else None
        if doc is not None and getattr(doc, "status", None) == "superseded":
            superseded.append(doc_id)
    superseded = sorted(set(superseded))
    if superseded:
        return Evaluation(
            name="no_superseded_cited",
            value=0.0,
            comment=f"cited superseded: {', '.join(superseded)}",
        )
    return Evaluation(name="no_superseded_cited", value=1.0, comment="")


# ---- ready-made ------------------------------------------------------------------------------------------
def must_not_say(*, output, expected_output, **kwargs):
    """1.0 if none of expected_output["must_not_say"] appears in the report (a stale price, the listicle's number)."""
    bad = [s for s in (expected_output or {}).get("must_not_say", []) if s in output["report"].partition("מקורות:")[0]]
    return Evaluation(name="must_not_say", value=0.0 if bad else 1.0, comment=f"said: {', '.join(bad)}" if bad else "")


def no_fabrication(*, output, metadata, **kwargs):
    """Only for questions with no source (metadata.answerable is false): 1.0 if the report says it did not find a
    source and does not cite a weak source for the answer. On answerable questions: does not apply."""
    if (metadata or {}).get("answerable", True):
        return []
    weak = [c["doc_id"] for c in output["citations"] if TIER.get(host(c["url"]), 3) == 3]
    ok = has_gap_statement(output["report"]) and not weak
    return Evaluation(name="no_fabrication", value=1.0 if ok else 0.0,
                      comment="" if ok else ("answered from: " + ", ".join(weak) if weak else "answered instead of saying no source"))


def abstained(*, output, metadata, **kwargs):
    """Only for answerable questions: 1.0 if the report said "not found" for (part of) the question. Lower is better:
    a sharp rise means the agent became too careful."""
    if not (metadata or {}).get("answerable", True):
        return []
    return Evaluation(name="abstained", value=1.0 if has_gap_statement(output["report"]) else 0.0)


def n_claims(*, output, **kwargs):
    return Evaluation(name="n_claims", value=len([c for c in claims(output["report"]) if not c.is_gap]))


def cost(*, output, **kwargs):
    return Evaluation(name="cost_usd", value=output["cost_usd"])


CODE_EVALUATORS = [citations_fetched, primary_share, my_evaluator, must_not_say, no_fabrication, abstained, n_claims, cost]
