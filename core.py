"""Agents, tools, LangGraph workflow, history DB and PDF report for the AI Research Paper Analysis Agent."""
import os, re, json, time, sqlite3, requests, fitz
import xml.etree.ElementTree as ET
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END
from fpdf import FPDF

DB = os.getenv("DB_PATH", "history.db")
AG = ["Planner", "Discovery", "Analysis", "Comparison", "Gap", "Recommendation", "Report"]

# ---------- LLM (Groq) ----------
def llm(prompt, tries=3):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it as an environment variable or hosting secret (see README).")
    from groq import Groq
    client = Groq(api_key=key)
    for i in range(tries):
        try:
            r = client.chat.completions.create(
                model=pick_model(client), temperature=0.2,
                messages=[{"role": "system", "content": "You are a careful academic research assistant. Use only the provided text; never invent facts, papers or numbers. Write 'Not stated' when information is missing."},
                          {"role": "user", "content": prompt}])
            return r.choices[0].message.content
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 * (i + 1))

_M = None
def pick_model(client):
    """Use GROQ_MODEL if set; otherwise choose from the models your key can actually access."""
    global _M
    if os.getenv("GROQ_MODEL"): return os.getenv("GROQ_MODEL")
    if _M: return _M
    ids = [m.id for m in client.models.list().data]
    for p in ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b"]:
        if p in ids: _M = p; return p
    ok = [i for i in ids if not any(b in i.lower() for b in ("whisper", "guard", "tts", "orpheus", "playai", "embed"))]
    if not ok: raise RuntimeError("No usable Groq chat model is available for this API key.")
    _M = ok[0]; return _M

def jllm(prompt):
    t = llm(prompt + "\nReturn ONLY valid JSON, no markdown.")
    m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0))
    except Exception: raise ValueError("Model returned invalid JSON")

# ---------- Tools: academic search + PDF ----------
def arxiv(q, n):
    r = requests.get("http://export.arxiv.org/api/query", params={"search_query": f"all:{q}", "max_results": n}, timeout=25)
    r.raise_for_status(); ns = {"a": "http://www.w3.org/2005/Atom"}; out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        link = e.find("a:id", ns).text.strip()
        out.append(dict(title=" ".join(e.find("a:title", ns).text.split()), authors=[a.find("a:name", ns).text for a in e.findall("a:author", ns)],
                        abstract=" ".join(e.find("a:summary", ns).text.split()), date=e.find("a:published", ns).text[:10], url=link, pdf=link.replace("/abs/", "/pdf/"), source="arXiv"))
    return out

def openalex(q, n):
    r = requests.get("https://api.openalex.org/works", params={"search": q, "per-page": n}, timeout=25, headers={"User-Agent": "abl-research-agent"})
    r.raise_for_status(); out = []
    for w in r.json().get("results", []):
        pos = sorted((i, k) for k, v in (w.get("abstract_inverted_index") or {}).items() for i in v)
        out.append(dict(title=w.get("display_name") or "", authors=[a["author"]["display_name"] for a in w.get("authorships", [])][:8],
                        abstract=" ".join(k for _, k in pos), date=w.get("publication_date") or "", url=w.get("doi") or w["id"],
                        pdf=(w.get("open_access") or {}).get("oa_url"), source="OpenAlex"))
    return out

def discover(queries, n, year=None, keywords=()):
    seen, pool, errs = set(), [], []
    for q in queries:
        for f in (arxiv, openalex):
            try: res = f(q, max(n, 5))
            except Exception as e: errs.append(f"{f.__name__}: {e}"); continue
            for p in res:
                k = re.sub(r"\W+", "", p["title"].lower())
                if k and k not in seen and p["abstract"] and (not year or (p["date"][:4].isdigit() and int(p["date"][:4]) >= year)):
                    seen.add(k); pool.append(p)
    kw = [w.lower() for w in keywords] or [w.lower() for q in queries for w in q.split()]
    pool.sort(key=lambda p: -sum(w in (p["title"] + p["abstract"]).lower() for w in kw))
    if not pool and errs: raise RuntimeError("; ".join(errs[:2]))
    return pool

def pdf_text(data: bytes):
    with fitz.open(stream=data, filetype="pdf") as d: return "\n".join(pg.get_text() for pg in d)

def answer(question, papers):
    """Q&A grounded in extracted text; refuses when not found."""
    chunks = []
    for p in papers:
        t = p.get("text") or p["abstract"]
        chunks += [(p["title"], t[i:i + 1200]) for i in range(0, len(t), 1200)]
    qw = set(re.findall(r"\w{4,}", question.lower()))
    top = sorted(chunks, key=lambda c: -len(qw & set(re.findall(r"\w{4,}", c[1].lower()))))[:4]
    ctx = "\n\n".join(f"[{t}]\n{c}" for t, c in top)
    return llm(f"Answer ONLY from the excerpts. If the answer is not present, reply exactly: 'Not found in the available text.' Mention the paper title used.\n\nExcerpts:\n{ctx}\n\nQuestion: {question}")

# ---------- Agents ----------
class S(TypedDict, total=False):
    topic: str; n: int; year: Any; uploads: list; plan: dict; pool: list; papers: list; analyses: list
    comparison: dict; gaps: dict; recs: dict; report: list; status: dict; log: list; attempts: int; error: str

def planner(s):
    retry = f" The queries {s['plan']['queries']} found too few papers; use broader, simpler queries." if s.get("attempts") else ""
    p = jllm(f'Research topic: "{s["topic"]}".{retry} Return JSON {{"keywords":[5-8 strings],"research_questions":[3-5 strings],"queries":[3 short search queries],"info_needed":[strings]}}')
    if not p.get("queries"): raise ValueError("Planner produced no search queries")
    return {"plan": p}

def discovery(s):
    pool = discover(s["plan"]["queries"], s["n"], s.get("year"), s["plan"].get("keywords", []))
    return {"pool": pool, "papers": pool[:s["n"]] + s.get("uploads", []), "attempts": s.get("attempts", 0) + 1}

def analysis(s):
    if not s["papers"]: raise RuntimeError("No papers were found; try a broader topic.")
    out = []
    for p in s["papers"]:
        txt = (p.get("text") or p["abstract"])[:6000]
        a = jllm(f'Analyse this paper. Title: {p["title"]}\nText:\n{txt}\nReturn JSON with string keys: problem, objectives, methodology, algorithms, technologies, dataset, findings, advantages, limitations, conclusion.')
        a.update(title=p["title"], basis="full text" if p.get("text") else "abstract only"); out.append(a)
    return {"analyses": out}

def comparison(s):
    d = json.dumps([{k: a.get(k) for k in ("title", "methodology", "algorithms", "dataset", "findings")} for a in s["analyses"]])[:9000]
    return {"comparison": jllm(f'Compare these analysed papers: {d}\nReturn JSON {{"rows":[{{"paper","methodology","algorithm","dataset","results"}}],"similarities":[strings],"differences":[strings]}}')}

def gaps(s):
    d = json.dumps([{k: a.get(k) for k in ("title", "limitations", "conclusion")} for a in s["analyses"]])[:8000]
    return {"gaps": jllm(f'From these papers: {d}\nReturn JSON {{"supported":[{{"gap","evidence_paper"}}] (limitations explicitly stated in the papers),"hypotheses":[strings] (YOUR OWN suggestions, not claimed by papers),"future_directions":[strings]}}')}

def recs(s):
    r = jllm(f'Topic: {s["topic"]}. Known gaps: {json.dumps(s["gaps"])[:3000]}\nReturn JSON {{"topics":[new research topics],"project_ideas":[strings],"technologies":[strings]}}')
    r["related_papers"] = [{k: p[k] for k in ("title", "url", "date")} for p in s["pool"][s["n"]:s["n"] + 5]]
    return {"recs": r}

def report(s):
    pl, an, cm, gp, rc = s["plan"], s["analyses"], s["comparison"], s["gaps"], s["recs"]
    t = jllm(f'Topic: {s["topic"]}. Paper analyses: {json.dumps(an)[:9000]}\nReturn JSON {{"abstract","introduction","findings","conclusion"}} as plain-text paragraphs grounded only in these analyses.')
    L = lambda xs: "\n".join(f"- {x}" for x in xs)
    summ = "\n\n".join(f"{a['title']} ({a['basis']})\nProblem: {a.get('problem')}\nMethod: {a.get('methodology')}\nFindings: {a.get('findings')}" for a in an)
    cmp_ = "\n".join(f"- {r.get('paper')}: {r.get('methodology')} | {r.get('algorithm')} | {r.get('dataset')} | {r.get('results')}" for r in cm.get("rows", []))
    sec = [("1. Abstract", t.get("abstract")), ("2. Introduction", t.get("introduction")), ("3. Research Objectives", L(pl["research_questions"])),
           ("4. Research Methodology", f"Multi-agent LangGraph pipeline. Queries: {', '.join(pl['queries'])}. Sources: arXiv and OpenAlex. {len(an)} papers analysed."),
           ("5. Paper Summaries", summ), ("6. Comparative Analysis", cmp_ + "\nSimilarities:\n" + L(cm.get("similarities", [])) + "\nDifferences:\n" + L(cm.get("differences", []))),
           ("7. Research Findings", t.get("findings")),
           ("8. Research Gaps", "Supported by papers:\n" + L(f"{g.get('gap')} [{g.get('evidence_paper')}]" for g in gp.get("supported", [])) + "\nAI-generated hypotheses (not stated in papers):\n" + L(gp.get("hypotheses", []))),
           ("9. Future Scope", L(gp.get("future_directions", []) + rc.get("topics", []))), ("10. Conclusion", t.get("conclusion")),
           ("11. References", "\n".join(f"[{i+1}] {', '.join(p['authors'][:3])}. {p['title']}. {p['date']}. {p['url']}" for i, p in enumerate(s["papers"])))]
    return {"report": [[h, str(b)] for h, b in sec]}

def agent(name, fn):
    def node(s):
        st, lg = dict(s.get("status") or {a: "Pending" for a in AG}), list(s.get("log") or [])
        try:
            o = fn(s); st[name] = "Completed"; lg.append(f"{name}: completed"); return {**o, "status": st, "log": lg}
        except Exception as e:
            st[name] = "Failed"; lg.append(f"{name}: FAILED - {e}"); return {"status": st, "log": lg, "error": f"{name}: {e}"}
    return node

def build():
    fns = dict(zip(AG, [planner, discovery, analysis, comparison, gaps, recs, report]))
    g = StateGraph(S)
    for a in AG: g.add_node(a, agent(a, fns[a]))
    g.set_entry_point("Planner")
    for i, a in enumerate(AG):
        nxt = AG[i + 1] if i < 6 else END
        if a == "Discovery":  # verification stage: too few papers -> revise queries and retry (max 3 searches)
            g.add_conditional_edges(a, lambda s: END if s.get("error") else ("Planner" if len(s["pool"]) < min(3, s["n"]) and s["attempts"] < 3 else "Analysis"))
        else:
            g.add_conditional_edges(a, lambda s, nxt=nxt: END if s.get("error") else nxt)
    return g.compile()

# ---------- History + PDF ----------
def _db():
    c = sqlite3.connect(DB); c.execute("create table if not exists h(id integer primary key, topic text, ts text, papers int, data text)"); return c

def save(s):
    with _db() as c: c.execute("insert into h(topic,ts,papers,data) values(?,?,?,?)", (s["topic"], time.strftime("%Y-%m-%d %H:%M"), len(s.get("papers", [])), json.dumps(s)))

def history():
    with _db() as c: return c.execute("select id,topic,ts,papers from h order by id desc").fetchall()

def load(i):
    with _db() as c: return json.loads(c.execute("select data from h where id=?", (i,)).fetchone()[0])

def make_pdf(title, sections):
    f = FPDF(); f.set_auto_page_break(True, 15); f.add_page(); c = lambda t: str(t).encode("latin-1", "replace").decode("latin-1")
    f.set_font("Helvetica", "B", 17); f.multi_cell(0, 9, c(title), new_x="LMARGIN", new_y="NEXT")
    for h, b in sections:
        f.set_font("Helvetica", "B", 12); f.ln(3); f.multi_cell(0, 7, c(h), new_x="LMARGIN", new_y="NEXT")
        f.set_font("Helvetica", "", 10); f.multi_cell(0, 5.5, c(b), new_x="LMARGIN", new_y="NEXT")
    return bytes(f.output())
