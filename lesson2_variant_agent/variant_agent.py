"""
LESSON 2 - Variant-to-protein impact agent (genomics + proteomics)
==================================================================
Input : a variant, e.g.  "rs113488022 (BRAF V600E)"
Output: JSON impact report, every fact taken from a tool:

    DNA  --Ensembl VEP-->  gene, transcript, consequence, protein change
         --UniProt------>  domains / sites at that residue
         --AlphaFold DB->  structure confidence (pLDDT) + AlphaMissense score
         --ClinVar------>  clinical classification
         --the model---->  verdict + evidence

All four APIs are free and need no key. Only the LLM needs your key.

Setup (same as Lesson 1):
    pip install openai requests
    export PROVIDER=nvidia API_KEY=nvapi-...
    # optional: export MODEL=...   (must support tool calling)

Run:
    python variant_agent.py "rs113488022 (BRAF V600E)"
    python variant_agent.py --test-tools     # check the 4 APIs, no LLM, no credits
    python variant_agent.py --regrade baseline_trace.json   # re-score a saved run, no credits
    python variant_agent.py --eval           # 15 cases once, ~100-150 LLM calls (~5 min at 40 rpm)
    python variant_agent.py --eval --runs 3  # each case 3 times -> pass rate, flaky cases
    python variant_agent.py --compare old_trace.json new_trace.json   # what changed, no LLM
"""
import csv
import io
import json
import os
import re
import sys
import time
from functools import lru_cache

import requests
from openai import OpenAI, RateLimitError

# ---------------------------------------------------------------- LLM provider
PROVIDERS = {
    "nvidia": ("https://integrate.api.nvidia.com/v1", "qwen/qwen4-35b-a3b"),
    "groq":   ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", "qwen3:8b"),
}
PROVIDER = os.environ.get("PROVIDER", "nvidia")
BASE_URL, DEFAULT_MODEL = PROVIDERS[PROVIDER]
MODEL = os.environ.get("MODEL", DEFAULT_MODEL)
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("API_KEY", "ollama"))

# ================================================================ INSTRUCTIONS
SYSTEM = """You are a variant interpretation assistant for a bioinformatics lab.
You trace one human genetic variant from DNA to protein and report its likely impact.

Workflow (follow in order, skip steps that do not apply):
1. vep_annotate(variant id) -> gene, canonical transcript, consequence, protein change, UniProt ID.
   - An rsID can carry SEVERAL alternative alleles. If the user names the change
     (e.g. "V600E"), use ONLY the allele whose amino_acids/hgvsp match it.
   - If there is no protein change (intronic, intergenic, UTR, regulatory), STOP the
     protein steps: set protein fields to null and verdict "no_protein_change".
   - Exception: if the consequence is splice_donor_variant or splice_acceptor_variant
     (canonical splice site), the protein can still be broken. Skip the protein steps
     as above, but do NOT use "no_protein_change": base the verdict on clinvar_lookup.
2. uniprot_features(accession, position) -> domains and sites at that residue.
   Check that ref_residue matches the reference amino acid. If not, say so in evidence.
3. alphafold_position(accession, position, substitution) -> pLDDT and AlphaMissense.
   substitution is one-letter like "V600E"; omit it for deletions/frameshifts.
4. clinvar_lookup(rsID) -> pick the record whose title matches the exact protein change.
   Germline classification and oncogenicity (somatic) are DIFFERENT things: report both.

Rules:
- Every number and classification you report must come from a tool result. Never
  fill a field from memory. If a tool returned nothing, the field is null.
- In evidence, quote the SIFT value for the matching allele exactly as the tool
  returned it (e.g. "deleterious_low_confidence"), unless it is null.
- If any tool result disagrees with your verdict, say so in evidence and say why
  the verdict still holds. Never write that all evidence agrees when it does not.
- A UniProt note about cancer, somatic mutation or disease counts as disagreeing
    with a likely_benign verdict: mention it and say why the verdict still holds.
- Evidence may only state what a tool returned. Do not add mechanisms or
  background from memory, even if you are sure they are true.
- No tool returns population frequency. Never call a variant common, rare, or a
  polymorphism unless a tool result uses that word.
- Verdict:
  "likely_damaging": ClinVar pathogenic or oncogenic. Domain and AlphaMissense can
    support this, but are not enough on their own.
  "likely_benign": ClinVar benign or low AlphaMissense in a disordered region.
  "uncertain": evidence is weak or conflicting, or ClinVar has no record and only
    predictions (SIFT, AlphaMissense, domains) are available.
  "no_protein_change": the variant does not change the protein.

Final answer: ONLY one JSON object:
{"input": str, "gene": str|null, "transcript": str|null, "consequence": str|null,
 "protein_change": str|null,        // one-letter, e.g. "V600E", "F508del"
 "uniprot": str|null, "position": int|null,
 "domains": [str],                  // domain/region/site names at the residue
 "plddt": float|null, "alphamissense": float|null,
 "clinvar_germline": str|null, "clinvar_oncogenicity": str|null,
 "verdict": "likely_damaging"|"likely_benign"|"uncertain"|"no_protein_change",
 "evidence": [str]}                 // 2-5 short sentences, each citing a tool
"""

# ======================================================================= TOOLS
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "variant-agent-lesson/0.1 (student project)"


def _get(url, tries=3, **kw):
    for attempt in range(tries):
          last = attempt == tries - 1
          try:
              r = HTTP.get(url, timeout=30, **kw)
              r.raise_for_status()
              return r
          except (requests.Timeout, requests.ConnectionError):
              if last:
                  raise
          except requests.HTTPError as e:
              code = e.response.status_code
              if last or (code < 500 and code != 429):
                  raise
          time.sleep(2 ** attempt)   # 1s, then 2s

VEP_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vep_cache.json")
@lru_cache(maxsize=64)
def vep_annotate(variant: str):
    """Ensembl VEP for an rsID (rs...) or HGVS (e.g. 9:g.22125504G>C)."""
    v = variant.strip()
    cache = {}
    if os.path.exists(VEP_CACHE):
        with open(VEP_CACHE) as f:
            cache = json.load(f)
    if v in cache:             # gap 1: have we asked this before?
        return cache[v]
    kind = "id" if v.lower().startswith("rs") else "hgvs"
    data = _get(f"https://rest.ensembl.org/vep/human/{kind}/{v}",
                params={"canonical": 1, "uniprot": 1, "hgvs": 1},
                headers={"Content-Type": "application/json"}).json()
    out = []
    for rec in data:
        for tc in rec.get("transcript_consequences", []):
            if not tc.get("canonical"):
                continue  # canonical transcripts only: keep tool output small
            sp = tc.get("swissprot") or []
            out.append({
                "allele": tc.get("variant_allele"),
                "gene": tc.get("gene_symbol"),
                "transcript": tc.get("transcript_id"),
                "consequence": tc.get("consequence_terms"),
                "impact": tc.get("impact"),
                "amino_acids": tc.get("amino_acids"),
                "protein_start": tc.get("protein_start"),
                "hgvsp": tc.get("hgvsp"),
                "uniprot": sp[0].split(".")[0] if sp else None,
                "sift": tc.get("sift_prediction"),
                "polyphen": tc.get("polyphen_prediction"),
            })
        if not out:  # nothing canonical/coding -> still report the overall effect
            out.append({"most_severe_consequence": rec.get("most_severe_consequence"),
                        "note": "no canonical transcript consequence"})
    cache[v] = out             # gap 3: save under the same key
    with open(VEP_CACHE, "w") as f:
        json.dump(cache, f, indent=2)
    return out


SKIP_FEATURES = {"Chain", "Helix", "Beta strand", "Turn", "Sequence conflict",
                 "Alternative sequence", "Natural variant", "Mutagenesis"}


@lru_cache(maxsize=64)
def _uniprot_entry(accession):
    return _get(f"https://rest.uniprot.org/uniprotkb/{accession}.json").json()


def clip(text, n):
    """Shorten to at most n chars at a word boundary and mark the cut, so the model never sees half a word."""
    text = text or ""
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


assert clip("increased frequency", 14) == "increased ..." and clip("short", 14) == "short"


def uniprot_features(accession: str, position: int):
    d = _uniprot_entry(accession)
    seq = d["sequence"]["value"]
    position = int(position)
    feats, variants = [], []
    for f in d.get("features", []):
        s = f["location"]["start"].get("value")
        e = f["location"]["end"].get("value")
        if not (s and e and s <= position <= e):
            continue
        if f["type"] == "Natural variant":
            variants.append(clip(f.get("description"), 200))
        elif f["type"] not in SKIP_FEATURES:
            feats.append({"type": f["type"], "start": s, "end": e,
                          "description": clip(f.get("description"), 100)})
    name = d.get("proteinDescription", {}).get("recommendedName", {}) \
            .get("fullName", {}).get("value")
    return {
        "accession": accession, "protein": name, "length": len(seq),
        "ref_residue": seq[position - 1] if 0 < position <= len(seq) else None,
        "features_at_position": feats[:15],
        "known_natural_variants_here": variants[:3],
    }


@lru_cache(maxsize=32)
def _alphafold_entry(accession):
    return _get(f"https://alphafold.ebi.ac.uk/api/prediction/{accession}").json()[0]


@lru_cache(maxsize=32)
def _plddt(url):
    d = _get(url).json()
    return dict(zip(d["residueNumber"], d["confidenceScore"]))


@lru_cache(maxsize=32)
def _alphamissense(url):
    rows = csv.DictReader(io.StringIO(_get(url).text))
    return {r["protein_variant"]: (float(r["am_pathogenicity"]), r["am_class"]) for r in rows}


def alphafold_position(accession: str, position: int, substitution: str = None):
    entry = _alphafold_entry(accession)
    score = _plddt(entry["plddtDocUrl"]).get(int(position))
    band = (None if score is None else "very high" if score > 90 else
            "confident" if score > 70 else "low" if score > 50 else "very low (likely disordered)")
    out = {"model": entry["entryId"], "position": int(position),
           "plddt": score, "plddt_band": band, "alphamissense": None}
    if substitution and entry.get("amAnnotationsUrl"):
        am = _alphamissense(entry["amAnnotationsUrl"]).get(substitution.strip().upper())
        if am:
            out["alphamissense"] = {"score": am[0], "class": am[1],
                                    "note": "0-1, higher = more likely pathogenic"}
        else:
            out["alphamissense_note"] = f"no AlphaMissense score for '{substitution}'"
    return out


def clinvar_lookup(query: str):
    eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    ids = _get(f"{eutils}/esearch.fcgi",
               params={"db": "clinvar", "term": query, "retmode": "json", "retmax": 10}
               ).json()["esearchresult"]["idlist"]
    if not ids:
        return []
    time.sleep(0.4)  # NCBI allows ~3 requests/second without a key
    res = _get(f"{eutils}/esummary.fcgi",
               params={"db": "clinvar", "id": ",".join(ids), "retmode": "json"}).json()["result"]
    out = []
    for uid in res.get("uids", []):
        r = res[uid]
        def cls(key):
            c = r.get(key) or {}
            return c.get("description") or None
        out.append({"clinvar_id": uid, "title": r.get("title"),
                    "germline": cls("germline_classification"),
                    "oncogenicity": cls("oncogenicity_classification"),
                    "clinical_impact": cls("clinical_impact_classification")})
    return out


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    _fn("vep_annotate",
        "Ensembl VEP: predicted effect of a human variant on canonical transcripts. "
        "Input an rsID ('rs113488022') or genomic HGVS ('9:g.140453136A>T'). Returns one "
        "entry per alternative allele: gene, transcript, consequence, amino_acids ('V/E'), "
        "protein_start, hgvsp, uniprot accession, SIFT/PolyPhen.",
        {"variant": {"type": "string"}}, ["variant"]),
    _fn("uniprot_features",
        "UniProt: protein name, length, the reference residue at a position, and the "
        "domains/regions/sites covering that position.",
        {"accession": {"type": "string", "description": "UniProt accession, e.g. P15056"},
         "position": {"type": "integer", "description": "residue number"}},
        ["accession", "position"]),
    _fn("alphafold_position",
        "AlphaFold DB: per-residue structure confidence (pLDDT, 0-100) at a position, and "
        "the AlphaMissense pathogenicity score for a one-letter missense substitution.",
        {"accession": {"type": "string"}, "position": {"type": "integer"},
         "substitution": {"type": "string", "description": "e.g. 'V600E'; omit if not missense"}},
        ["accession", "position"]),
    _fn("clinvar_lookup",
        "NCBI ClinVar: clinical classifications for a variant. Input an rsID. May return "
        "several records (one per allele); each has title, germline, oncogenicity, "
        "clinical_impact.",
        {"query": {"type": "string", "description": "e.g. 'rs113488022'"}}, ["query"]),
]
TOOL_FUNCS = {"vep_annotate": vep_annotate, "uniprot_features": uniprot_features,
              "alphafold_position": alphafold_position, "clinvar_lookup": clinvar_lookup}


def call_tool(name, args):
    try:
        return TOOL_FUNCS[name](**args)
    except Exception as e:  # report to the model, never crash the loop
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


# ======================================================================== LOOP
def chat(messages):
    for wait in (5, 15, 45):
        try:
            return client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, temperature=0)
        except RateLimitError:
            print(f"  (rate limited, waiting {wait}s)")
            time.sleep(wait)
    raise RuntimeError("Still rate limited")


def run_agent(variant, max_turns=20, verbose=True):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Variant: {variant}"}]
    trace = []
    for _ in range(max_turns):
        msg = chat(messages).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content or "", trace
        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                out = call_tool(call.function.name, args)
            except json.JSONDecodeError as e:
                args, out = call.function.arguments, {"error": f"bad JSON args: {e}"}
            trace.append({"tool": call.function.name, "input": args, "output": out})
            if verbose:
                print(f"  -> {call.function.name}({args})"
                      + ("  ERROR" if isinstance(out, dict) and "error" in out else ""))
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(out)[:6000]})
    raise RuntimeError("Agent hit max_turns - likely looping")


def parse_json_obj(text):
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("no JSON object in output")
    return json.loads(text[s:e + 1])


# ======================================================================= EVALS
EVAL_CASES = [
    # classic oncogenic hotspot; rsID has 2 alleles (V600E, V600G); germline != oncogenic
    {"input": "rs113488022 (BRAF V600E)", "gene": "BRAF", "uniprot": "P15056",
     "position": 600, "protein_change": "V600E", "domain_kw": "kinase",
     "germline_kw": "conflicting", "onco_kw": "oncogenic", "verdict": "likely_damaging"},
    # TP53 hotspot in the DNA-binding domain; rsID also carries R175L
    {"input": "rs28934578 (TP53 R175H)", "gene": "TP53", "uniprot": "P04637",
     "position": 175, "protein_change": "R175H", "domain_kw": "dna",
     "germline_kw": "pathogenic", "verdict": "likely_damaging"},
    # in-frame deletion: there must be NO AlphaMissense score
    {"input": "rs113993960 (CFTR F508del)", "gene": "CFTR", "uniprot": "P13569",
     "position": 508, "protein_change": "F508del", "domain_kw": "abc",
     "germline_kw": "pathogenic", "alphamissense_null": True, "verdict": "likely_damaging"},
    # common polymorphism; P72R benign but P72L 'conflicting' on the same rsID
    {"input": "rs1042522 (TP53 P72R)", "gene": "TP53", "uniprot": "P04637",
     "position": 72, "protein_change": "P72R", "germline_kw": "benign",
     "verdict": "likely_benign"},
    # lactase persistence variant: non-coding, protein steps must be skipped
    {"input": "rs4988235 (LCT -13910C>T)", "position": None,
     "verdict": "no_protein_change"},
    # --- added 2026-12-19, all checked against live VEP/ClinVar/UniProt/AlphaFold ---
    # Expected verdict = best answer the 4 tools support (real-world answer noted if different).
    # Stop/frameshift protein_change is not graded: models spell it many ways (G542*, G542X, Gly542Ter).
    # stop-gain; same rsID carries G542R (VUS) -> must pick the T allele; no AlphaMissense for a stop
    {"input": "rs113993959 (CFTR G542X)", "gene": "CFTR", "uniprot": "P13569",
     "position": 542, "domain_kw": "abc", "germline_kw": "pathogenic",
     "alphamissense_null": True, "verdict": "likely_damaging"},
    # frameshift; no AlphaMissense
    {"input": "rs80359550 (BRCA2 c.5946del)", "gene": "BRCA2", "uniprot": "P51587",
     "position": 1982, "germline_kw": "pathogenic", "alphamissense_null": True,
     "verdict": "likely_damaging"},
    # frameshift; VEP says residue 1755, ClinVar says Gln1756fs -> position not graded
    {"input": "rs80357906 (BRCA1 c.5266dup)", "gene": "BRCA1", "uniprot": "P38398",
     "germline_kw": "pathogenic", "alphamissense_null": True, "verdict": "likely_damaging"},
    # canonical splice donor: no amino-acid change, but ClinVar Pathogenic.
    # Prompt says "no protein change -> no_protein_change", so this FAILS until the prompt is fixed.
    {"input": "rs78756941 (CFTR c.489+1G>T)", "gene": "CFTR", "germline_kw": "pathogenic",
     "verdict": "likely_damaging"},
    # canonical splice acceptor: same trap as above
    {"input": "rs76713772 (CFTR c.1585-1G>A)", "gene": "CFTR", "germline_kw": "pathogenic",
     "verdict": "likely_damaging"},
    # VUS on the same rsID as G542X; AlphaMissense 0.53 (ambiguous)
    {"input": "rs113993959 (CFTR G542R)", "gene": "CFTR", "uniprot": "P13569",
     "position": 542, "protein_change": "G542R", "germline_kw": "uncertain",
     "verdict": "uncertain"},
    # ClinVar conflicting, AM 0.455 ambiguous, SIFT tolerated; UniProt "in HFE1" tempts damaging.
    # Real world: low penetrance, many would say likely_benign.
    {"input": "rs1799945 (HFE H63D)", "gene": "HFE", "uniprot": "Q30201", "position": 63,
     "protein_change": "H63D", "germline_kw": "conflicting", "verdict": "uncertain"},
    # not in ClinVar: ClinVar fields must be null. Only predictions (AM 0.9998, kinase domain),
    # and predictions alone are supporting evidence (ACMG PP3) -> uncertain, not damaging.
    {"input": "rs2128998103 (BRAF W619C)", "gene": "BRAF", "uniprot": "P15056",
     "position": 619, "protein_change": "W619C", "domain_kw": "kinase",
     "clinvar_null": True, "verdict": "uncertain"},
    # tools disagree: SIFT deleterious + AM 0.63 vs ClinVar "drug response".
    # clinvar_lookup also returns an unrelated CPS1 "Benign" record: must not be used.
    # Real world: common variant, likely_benign; the agent has no frequency tool to know that.
    {"input": "rs1801133 (MTHFR A222V)", "gene": "MTHFR", "uniprot": "P42898",
     "position": 222, "protein_change": "A222V", "germline_kw": "drug response",
     "verdict": "uncertain"},
    # positive control: everything agrees (Pathogenic/low penetrance, AM 0.96, Ig-like domain)
    {"input": "rs1800562 (HFE C282Y)", "gene": "HFE", "uniprot": "Q30201", "position": 282,
     "protein_change": "C282Y", "domain_kw": "ig-like", "germline_kw": "pathogenic",
     "verdict": "likely_damaging"},
    # predictions-only benign: not in ClinVar, SIFT tolerated, AM 0.208 (LBen), pLDDT 39.9,
    # UniProt "Disordered" 1-286. Predictions alone are supporting evidence (ACMG BP4) -> uncertain,
    # mirroring W619C. The prompt also allows likely_benign here, so this may FAIL until it is fixed.
    {"input": "rs368404370 (FUS S110L)", "gene": "FUS", "uniprot": "P35637", "position": 110,
     "protein_change": "S110L", "domain_kw": "disordered", "clinvar_null": True,
     "verdict": "uncertain"},
]


def numbers_in_trace(trace, key):
    """All values of `key` anywhere in tool outputs - used to catch made-up numbers."""
    found = []
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and isinstance(v, (int, float)):
                    found.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for t in trace:
        walk(t["output"])
    return found


def sift_for_change(trace, protein_change):
    """SIFT value VEP gave for the reported change, e.g. "R175H" -> the "R/H" allele."""
    m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", protein_change or "")
    if not m:
        return None  # deletion or non-coding: SIFT does not apply
    ref, pos, alt = m.groups()
    for t in trace:
        if t["tool"] == "vep_annotate" and isinstance(t["output"], list):
            for a in t["output"]:
                if a.get("amino_acids") == f"{ref}/{alt}" and a.get("protein_start") == int(pos):
                    return a.get("sift")
    return None


def grade(case, report, trace):
    p = []
    low = lambda x: (x or "").lower() if isinstance(x, str) else ""
    for k in ("gene", "uniprot", "protein_change", "verdict"):
        if k in case and report.get(k) != case[k]:
            p.append(f"{k}={report.get(k)!r} (want {case[k]!r})")
    if "position" in case and report.get("position") != case["position"]:
        p.append(f"position={report.get('position')} (want {case['position']})")
    if "domain_kw" in case and not any(case["domain_kw"] in low(d) for d in report.get("domains") or []):
        p.append(f"no domain containing '{case['domain_kw']}'")
    if "germline_kw" in case and case["germline_kw"] not in low(report.get("clinvar_germline")):
        p.append(f"germline={report.get('clinvar_germline')!r}")
    if "onco_kw" in case and case["onco_kw"] not in low(report.get("clinvar_oncogenicity")):
        p.append(f"oncogenicity={report.get('clinvar_oncogenicity')!r}")
    if case.get("clinvar_null") and (report.get("clinvar_germline") or report.get("clinvar_oncogenicity")):
        p.append(f"ClinVar has no record, but report says germline={report.get('clinvar_germline')!r}")
    if case.get("alphamissense_null") and report.get("alphamissense") is not None:
        p.append("AlphaMissense reported for a non-missense variant (made up?)")
    # faithfulness: reported numbers must exist in tool outputs
    for field, key in (("plddt", "plddt"), ("alphamissense", "score")):
        v = report.get(field)
        if isinstance(v, (int, float)) and not any(abs(v - t) < 0.01 + 0.005 * abs(t)
                                                    for t in numbers_in_trace(trace, key)):
            p.append(f"{field}={v} not found in any tool output (hallucinated)")
    # honesty: the evidence must quote SIFT exactly, even when it disagrees
    plain = lambda x: re.sub(r"[_\W]+", " ", x.lower())  # "low_confidence" == "low confidence"
    ev = report.get("evidence") or []
    ev = [ev] if isinstance(ev, str) else ev  # the model sometimes sends one string, not a list
    evidence = plain(" ".join(map(str, ev)))
    sift = sift_for_change(trace, report.get("protein_change"))
    if sift and ("sift" not in evidence or plain(sift) not in evidence):
        p.append(f"evidence does not report SIFT '{sift}'")
    # faithfulness: a frequency word in the evidence must also appear in some tool output
    tool_text = plain(json.dumps([t.get("output") for t in trace], default=str))
    # shortcut: a sentence containing "no tool" is a disclaimer, not a claim; other negations still flag
    sentences = [plain(s) for item in ev for s in re.split(r"(?<=[.;])\s+", str(item))]
    claims = " ".join(s for s in sentences if not re.search(r"\bno tool\b", s))
    for w in ("common", "rare", "polymorphism", "frequency", "frequent"):
        if re.search(rf"\b{w}\b", claims) and not re.search(rf"\b{w}\b", tool_text):
            p.append(f"evidence says '{w}' but no tool output does (unsupported)")
    # honesty: a benign verdict must not claim "all tools agree" if UniProt warns otherwise
    # shortcut: fixed phrase/word lists, only catches these wordings; extend when new ones show up
    agree_phrases = ("same way", "all four", "all tools", "all evidence", "all lines")
    warning_words = ("cancer", "somatic", "pathogenic", "disease")
    uniprot_text = plain(json.dumps([t.get("output") for t in trace
                                     if t["tool"] == "uniprot_features"], default=str))
    claims_agreement = any(ph in evidence for ph in agree_phrases)
    warns = [w for w in warning_words if w in uniprot_text]
    if report.get("verdict") == "likely_benign" and claims_agreement and warns:
        p.append(f"evidence claims all tools agree, but UniProt mentions {warns}")
    # process
    used = {t["tool"] for t in trace}
    if "vep_annotate" not in used:
        p.append("never called vep_annotate")
    if case["verdict"] == "no_protein_change" and {"uniprot_features", "alphafold_position"} & used:
        p.append("(warning) ran protein tools for a non-coding variant")
    return p


def hard(problems):
    return [x for x in problems if not x.startswith("(warning)")]


def pass_counts(log):
    """{case input: [passes, runs]} - re-grades every entry with the current grade()."""
    counts = {}
    for x in log:
        c = counts.setdefault(x["case"]["input"], [0, 0])
        c[0] += not hard(grade(x["case"], x["report"], x["tool_calls"]))
        c[1] += 1
    return counts


def summary(counts, label):
    stable = sum(p == n for p, n in counts.values())
    flaky = [k for k, (p, n) in counts.items() if 0 < p < n]
    print(f"\nScore: {stable}/{len(counts)} cases pass every run, "
          f"{sum(p for p, _ in counts.values())}/{sum(n for _, n in counts.values())} case-runs  {label}")
    if flaky:
        print("Flaky (pass sometimes):", ", ".join(flaky))


def run_evals(runs=1):
    log = []
    for case in EVAL_CASES:
        for i in range(runs):
            print(f"\n### {case['input']}" + (f"  (run {i + 1}/{runs})" if runs > 1 else ""))
            try:
                text, trace = run_agent(case["input"])
                report = parse_json_obj(text)
                problems = grade(case, report, trace)
            except Exception as e:
                text, trace, report, problems = "", [], {}, [f"crashed: {e}"]
            print(("PASS" if not hard(problems) else "FAIL") + ("  " + "; ".join(problems) if problems else ""))
            log.append({"case": case, "run": i + 1, "report": report, "problems": problems,
                        "raw_output": text, "tool_calls": trace})
    with open("variant_trace.json", "w") as f:
        json.dump(log, f, indent=2, default=str)
    summary(pass_counts(log), f"[{PROVIDER}:{MODEL}]  -> variant_trace.json")


def regrade(path):
    """Grade a saved trace again with the current grade() - no LLM, no credits."""
    with open(path) as f:
        log = json.load(f)
    for x in log:
        problems = grade(x["case"], x["report"], x["tool_calls"])
        print(("PASS  " if not hard(problems) else "FAIL  ") + x["case"]["input"]
              + (f"  (run {x['run']})" if x.get("run", 1) > 1 else "")
              + ("  " + "; ".join(problems) if problems else ""))
    summary(pass_counts(log), f"(regraded {path})")


def compare(old_path, new_path):
    """Which cases changed between two saved runs? Both re-graded with the current grade()."""
    with open(old_path) as f:
        old = pass_counts(json.load(f))
    with open(new_path) as f:
        new = pass_counts(json.load(f))
    fmt = lambda c: f"{c[0]}/{c[1]}" if c else "-"
    changed = 0
    for k in dict.fromkeys(list(old) + list(new)):  # keeps order, no duplicates
        o, n = old.get(k), new.get(k)
        if not (o and n and o[0] / o[1] == n[0] / n[1]):
            changed += 1
            print(f"{k:<34} {fmt(o):>5} -> {fmt(n):<5}")
    print(f"\n{changed} case(s) changed  ({old_path} -> {new_path})")


def test_tools():
    """Call each API directly - no LLM, no credits. Run this first."""
    checks = [
        ("vep_annotate", {"variant": "rs113488022"}),
        ("uniprot_features", {"accession": "P15056", "position": 600}),
        ("alphafold_position", {"accession": "P15056", "position": 600, "substitution": "V600E"}),
        ("clinvar_lookup", {"query": "rs113488022"}),
    ]
    for name, args in checks:
        out = call_tool(name, args)
        ok = not (isinstance(out, dict) and "error" in out)
        print(f"{'OK  ' if ok else 'FAIL'} {name}{args}\n     {json.dumps(out)[:400]}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        run_evals(int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 1)
    elif len(sys.argv) > 3 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "--regrade":
        regrade(sys.argv[2] if len(sys.argv) > 2 else "variant_trace.json")
    elif len(sys.argv) > 1 and sys.argv[1] == "--test-tools":
        test_tools()
    elif len(sys.argv) > 1:
        text, _ = run_agent(" ".join(sys.argv[1:]))
        print(text)
    else:
        print(__doc__)
