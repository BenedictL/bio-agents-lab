"""
LESSON 1 - A minimal, real AI agent: gene-list triage
=====================================================
An agent is 4 parts:  MODEL + INSTRUCTIONS + TOOLS + LOOP.
This file has all four, plus an EVAL harness (part 5, the one people skip).

Works with any FREE OpenAI-compatible provider. Pick one:

    pip install openai requests

    # Groq (free, no card):     console.groq.com -> API Keys
    export PROVIDER=groq   API_KEY=gsk_...
    # NVIDIA (free credits):    build.nvidia.com -> Get API Key
    export PROVIDER=nvidia API_KEY=nvapi-...
    # Google Gemini (free tier): aistudio.google.com -> Get API key
    export PROVIDER=gemini API_KEY=...
    # Ollama on your own laptop (free forever, no key): ollama.com
    #   ollama pull qwen3:8b
    export PROVIDER=ollama

    Optional: export MODEL=...   (model names change - copy one from the
    provider's model list; it MUST support tool/function calling)

Run:
    python gene_agent.py TP53 BRCA1 p53 1-Mar FAKEGENE123
    python gene_agent.py --eval                 # run the test suite
"""
import json
import sys

import os
import time

import requests
from openai import OpenAI, RateLimitError

PROVIDERS = {  # base_url, default model (check the provider's list if it 404s)
    "groq":   ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "qwen/qwen4-35b-a3b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", "qwen3:8b"),
}
PROVIDER = os.environ.get("PROVIDER", "groq")
BASE_URL, DEFAULT_MODEL = PROVIDERS[PROVIDER]
MODEL = os.environ.get("MODEL", DEFAULT_MODEL)
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("API_KEY", "ollama"))

# =====================================================================
# 1. INSTRUCTIONS - the system prompt. Treat it like a spec, not a vibe.
#    Structure: role -> goal -> rules -> exact output format.
# =====================================================================
SYSTEM = """You are a gene-list triage assistant for a bioinformatics lab.

Goal: for each gene identifier the user gives, return the official human gene
symbol, Entrez ID, full name and a one-sentence function summary.

Rules:
- Call lookup_gene for EVERY identifier. Never answer from memory.
- If a lookup returns several hits, prefer an exact symbol match. If there is
  no clear winner, set status "ambiguous".
- If nothing matches, set status "not_found". Do not guess.
- If lookup_gene returns a "note" saying it corrected an Excel date, use its
  "hits" as usual but set status "excel_corrected".

Output: finish with ONLY a JSON list, one object per input, in input order:
{"input": str, "symbol": str|null, "entrez": str|null, "name": str|null,
 "summary": str|null, "status": "ok"|"ambiguous"|"not_found"|"excel_corrected"}
"""
# EXERCISE: the eval below will fail on "1-Mar". Find out why from the trace,
# then fix it. Decide: is this a prompt fix, a tool fix, or both?

# =====================================================================
# 2. TOOLS - the model only sees the name, description and schema.
#    The description IS a prompt: say what it does, returns, and when to use it.
# =====================================================================
TOOLS = [{"type": "function", "function": {
    "name": "lookup_gene",
    "description": (
        "Search MyGene.info for a HUMAN gene by symbol, alias, or Entrez/Ensembl ID. "
        "Returns up to 5 hits, best first, each with symbol, name, entrez, aliases, "
        "summary. Returns [] if nothing matches. Call once per identifier."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "e.g. 'TP53', 'p53', '7157'"}
        },
        "required": ["query"],
    },
}}]


EXCEL_MONTHS = {"Mar": "MARCH", "Sep": "SEPT", "Dec": "DEC"}


def excel_date_to_gene(query):
    """'1-Mar' -> 'MARCH1'. Returns None if query is not an Excel date."""
    parts = query.split("-")
    if len(parts) != 2:
        return None
    number, month = parts
    month = month.capitalize()  # the model may send "1-mar"
    if not number.isdigit() or month not in EXCEL_MONTHS:
        return None
    return EXCEL_MONTHS[month] + number


def lookup_gene(query: str):
    fixed = excel_date_to_gene(query)
    search = fixed if fixed else query
    r = requests.get(
        "https://mygene.info/v3/query",
        params={"q": search, "species": "human", "size": 5,
                "fields": "symbol,name,entrezgene,alias,summary"},
        timeout=15,
    )
    r.raise_for_status()
    hits = [
        {
            "symbol": h.get("symbol"),
            "name": h.get("name"),
            "entrez": str(h["entrezgene"]) if h.get("entrezgene") else None,
            "aliases": h.get("alias"),
            "summary": (h.get("summary") or "")[:300],  # keep tool output small
        }
        for h in r.json().get("hits", [])
    ]
    if fixed:
        return {"note": f"'{query}' looks like an Excel date; searched '{fixed}' instead",
                "hits": hits}
    return hits


TOOL_FUNCS = {"lookup_gene": lookup_gene}


def call_tool(name, args):
    # Never let a tool crash the agent: return the error so the model can react.
    try:
        return TOOL_FUNCS[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# =====================================================================
# 3. THE LOOP - ask model -> run the tools it asks for -> feed results back
#    -> repeat until it stops asking. Always cap the turns.
# =====================================================================
def chat(messages):
    # Free tiers rate-limit hard (HTTP 429). Back off and retry, don't crash.
    for wait in (5, 15, 45):
        try:
            return client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, temperature=0)
        except RateLimitError:
            print(f"  (rate limited, waiting {wait}s)")
            time.sleep(wait)
    raise RuntimeError("Still rate limited - wait a bit or switch provider")


def run_agent(user_text, max_turns=15, verbose=True):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_text}]
    trace = []  # every tool call, saved for error analysis
    for _ in range(max_turns):
        msg = chat(messages).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:  # model is done
            return msg.content or "", trace

        for call in msg.tool_calls:
            # Open models sometimes emit broken JSON arguments. Report, don't crash.
            try:
                args = json.loads(call.function.arguments or "{}")
                out = call_tool(call.function.name, args)
            except json.JSONDecodeError as e:
                args, out = call.function.arguments, {"error": f"bad JSON args: {e}"}
            trace.append({"tool": call.function.name, "input": args, "output": out})
            if verbose:
                print(f"  -> {call.function.name}({args}) : "
                      f"{len(out) if isinstance(out, list) else out} hits")
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(out)})
    raise RuntimeError("Agent hit max_turns - likely looping")


def parse_json_list(text):
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON list in output:\n{text}")
    return json.loads(text[start:end + 1])


# =====================================================================
# 4. EVALS - a fixed set of cases with known answers. Check the OUTCOME
#    (right answer?) and the PROCESS (did it actually use the tool?).
# =====================================================================
EVAL_CASES = [
    {"input": "TP53",        "entrez": "7157",  "status": "ok"},
    {"input": "BRCA1",       "entrez": "672",   "status": "ok"},
    {"input": "p53",         "entrez": "7157"},                     # alias
    {"input": "FAKEGENE123", "entrez": None,    "status": "not_found"},
    {"input": "1-Mar",       "entrez": "55016", "status": "excel_corrected"},  # MARCHF1
]


def run_evals():
    inputs = [c["input"] for c in EVAL_CASES]
    text, trace = run_agent("Triage these genes: " + ", ".join(inputs))
    with open("trace.json", "w") as f:
        json.dump({"final_output": text, "tool_calls": trace}, f, indent=2)

    try:
        rows = {r["input"]: r for r in parse_json_list(text)}
    except Exception as e:
        print("FAIL: output format broken ->", e)
        return

    queried = {str(t["input"].get("query", "")).upper()
               for t in trace if isinstance(t["input"], dict)}
    passed = 0
    for case in EVAL_CASES:
        row = rows.get(case["input"])
        problems = []
        if row is None:
            problems.append("missing from output")
        else:
            if "entrez" in case and row.get("entrez") != case["entrez"]:
                problems.append(f"entrez {row.get('entrez')} != {case['entrez']}")
            if "status" in case and row.get("status") != case["status"]:
                problems.append(f"status {row.get('status')} != {case['status']}")
        if not queried:
            problems.append("no tool calls at all (answered from memory?)")
        ok = not problems
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['input']:<12} {'; '.join(problems)}")
    print(f"\nScore: {passed}/{len(EVAL_CASES)}  [{PROVIDER}:{MODEL}]  "
          f"(full trace saved to trace.json)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        run_evals()
    elif len(sys.argv) > 1:
        out, _ = run_agent("Triage these genes: " + ", ".join(sys.argv[1:]))
        print(out)
    else:
        print(__doc__)
