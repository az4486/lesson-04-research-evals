"""The research agent: a model, two tools (search, fetch) and a loop.

    from research.agent import research
    out = research("מה השתנה באחריות על הסוללה בין 2023 ל־2025?", prompt_version="v2")

The result is a dict. The evaluators read it:
    report        the answer, with [n] citations and a "מקורות:" list
    citations     [{"n": 1, "doc_id": ..., "url": ...}], parsed from the "מקורות:" list
    fetched       the doc_ids the agent really opened, recorded by the tool code (not what the model says)
    searched      the doc_ids that appeared in search results
    cost_usd, llm_calls, trace_id

The whole run is one Langfuse trace: an agent observation, a generation per model call, a tool per tool call.
"""
import hashlib
import json
import random
import re

from research.config import LLM_BACKEND
from research.corpus import corpus
from research.llm import make_llm
from research.pricing import cost_details
from research.prompts import system_prompt
from research.tracing import get_langfuse

MAX_STEPS = 6

TOOLS = [
    {"name": "search", "description": "Search the company documents and the web. Returns up to 5 results: "
                                      "doc_id, title, url and a one-line snippet.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "fetch", "description": "Open one document by doc_id and return its full text, with its url, status "
                                     "(current or superseded) and update date.",
     "input_schema": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}},
]

SOURCE_LINE = re.compile(r"^\s*\[(\d+)\]\s*([\w\-./:]+)", re.M)


def parse_citations(report: str) -> list[dict]:
    """The "מקורות:" list -> [{"n", "doc_id", "url"}]. A doc_id that does not exist keeps url "" (a made-up source)."""
    _, _, tail = report.partition("מקורות:")
    out = []
    for n, ref in SOURCE_LINE.findall(tail):
        ref = ref.rstrip(".,")
        doc = corpus().docs.get(ref) or next((d for d in corpus().docs.values() if d.url == ref), None)
        out.append({"n": int(n), "doc_id": doc.id if doc else ref, "url": doc.url if doc else ""})
    return out


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def research(question: str, prompt_version: str = "v2", seed=None, backend: str = LLM_BACKEND) -> dict:
    rng = random.Random(_seed(question, prompt_version, seed)) if seed is not None else random.Random()
    llm = make_llm(backend, rng=rng)
    system = system_prompt(prompt_version)
    lf = get_langfuse()
    messages: list[dict] = [{"role": "user", "content": question}]
    fetched, searched = [], []
    pages: dict[str, str] = {}
    cost, calls, report = 0.0, 0, ""

    with lf.start_as_current_observation(as_type="agent", name="research-agent", input={"question": question},
                                         metadata={"prompt_version": prompt_version, "backend": backend}) as root:
        for _ in range(MAX_STEPS):
            with lf.start_as_current_observation(as_type="generation", name="research-llm", model=llm.model,
                                                 input=messages[-1]["content"]) as gen:
                resp = llm.complete(system, messages, TOOLS)
                costs = cost_details(llm.model, resp.usage)
                gen.update(output=resp.content, usage_details=resp.usage, cost_details=costs)
            cost += costs["total"]
            calls += 1
            messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b["type"] == "tool_use"]
            if not uses:
                report = "\n".join(b["text"] for b in resp.content if b["type"] == "text").strip()
                break
            results = []
            for b in uses:
                with lf.start_as_current_observation(as_type="tool", name=b["name"], input=b["input"]) as span:
                    try:
                        if b["name"] == "search":
                            hits = corpus().search(b["input"]["query"])
                            searched += [h["doc_id"] for h in hits]
                            content = json.dumps(hits, ensure_ascii=False)
                        else:
                            content = corpus().fetch(b["input"]["doc_id"])
                            fetched.append(b["input"]["doc_id"])
                            pages[b["input"]["doc_id"]] = content
                        span.update(output=content)
                        results.append({"type": "tool_result", "tool_use_id": b["id"], "content": content})
                    except Exception as e:     # an unknown doc_id, for example
                        span.update(level="ERROR", status_message=str(e))
                        results.append({"type": "tool_result", "tool_use_id": b["id"], "content": str(e),
                                        "is_error": True})
            messages.append({"role": "user", "content": results})
        else:
            report = "לא הספקתי לסיים את המחקר."
        # The pages the agent really opened, on the agent observation, so that a managed judge in Langfuse
        # (e.g. "Check Answer Groundedness") can map {{context}} to metadata.sources instead of to the question.
        sources = "\n\n".join(f"[{d}]\n{t}" for d, t in pages.items()) or "(the agent opened no pages)"
        root.update(output=report, metadata={"prompt_version": prompt_version, "backend": backend,
                                             "sources": sources})
        trace_id = lf.get_current_trace_id()

    return {"question": question, "prompt_version": prompt_version, "report": report,
            "citations": parse_citations(report), "fetched": list(dict.fromkeys(fetched)),
            "searched": list(dict.fromkeys(searched)), "cost_usd": round(cost, 6), "llm_calls": calls,
            "trace_id": trace_id}
