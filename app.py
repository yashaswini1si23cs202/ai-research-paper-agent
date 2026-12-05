import streamlit as st, pandas as pd, plotly.express as px
import core
st.set_page_config("AI Research Paper Analysis Agent", "🎓", layout="wide")
st.markdown("<style>h1,h2,h3{color:#0B2A5B}[data-testid=stSidebar]{background:#F3F6FB}[data-testid=stSidebar] *{color:#0B2A5B !important}.stApp{background:#FFFFFF}.stButton>button{background:#0B2A5B;color:#fff;border:0}</style>", unsafe_allow_html=True)
PAGES = ["Home", "Research Search", "Agent Execution", "Paper Analysis", "Paper Comparison", "Research Gaps", "Recommendations", "Final Report", "History"]
ICON = {"Pending": "⏳", "Running": "🔄", "Completed": "✅", "Failed": "❌"}
ss = st.session_state
ss.setdefault("page", "Home"); ss.setdefault("uploads", []); ss.setdefault("topic", "")
st.sidebar.title("🎓 Research Agent"); st.sidebar.radio("Navigation", PAGES, key="page")
R = ss.get("result")

def go(page, **kw):
    ss.page = page; ss.update(kw)

def need_result():
    if not R or not R.get("report") and not R.get("analyses"):
        st.info("No completed research yet. Start one from Home."); st.stop()

def status_table(st_, error=None):
    done = [a for a in core.AG if st_.get(a) in ("Completed", "Failed")]
    rows = []
    for a in core.AG:
        s = st_.get(a, "Pending")
        if s == "Pending" and not error and (a == core.AG[0] or st_.get(core.AG[core.AG.index(a) - 1]) == "Completed"): s = "Running"
        rows.append(f"{ICON[s]} **{a} Agent** — {s}")
    return "\n\n".join(rows)

page = ss.page
if page == "Home":
    st.title("AI Research Paper Analysis Agent")
    st.write("A multi-agent system (LangGraph) that searches real papers, analyses and compares them, finds research gaps and writes a report.")
    st.text_input("Research topic", key="topic", placeholder="e.g. Federated learning for healthcare")
    c1, c2 = st.columns(2); n = c1.slider("Papers to analyse", 3, 8, 5); y = c2.number_input("Published from year (0 = any)", 0, 2026, 0)
    st.button("Start Research", on_click=lambda: go("Agent Execution", pending=dict(topic=ss.topic.strip(), n=n, year=y or None)))
    st.caption("Examples:"); cols = st.columns(3)
    for col, t in zip(cols, ["Large language models for code generation", "Explainable AI in medical imaging", "Graph neural networks for fraud detection"]):
        col.button(t, key=t, on_click=lambda t=t: ss.update(topic=t))
    h = core.history(); a, b = st.columns(2); a.metric("Research sessions", len(h)); b.metric("Papers analysed", sum(x[3] for x in h))
    st.subheader("Recent research")
    for i, t, ts, k in h[:5]: st.write(f"**{t}** — {ts} — {k} papers")
elif page == "Research Search":
    st.title("Research Search"); t = st.text_input("Topic"); c1, c2 = st.columns(2); n = c1.slider("Number of papers", 3, 15, 8); y = c2.number_input("From year (0 = any)", 0, 2026, 0)
    if st.button("Search arXiv + OpenAlex"):
        if len(t.strip()) < 4: st.error("Enter a topic of at least 4 characters.")
        else:
            try:
                with st.spinner("Searching..."): res = core.discover([t.strip()], n, y or None)[:n]
                if not res: st.warning("No papers found. Try a broader topic.")
                for p in res:
                    with st.expander(f"{p['title']} ({p['date'][:4]}, {p['source']})"):
                        st.write("**Authors:** " + ", ".join(p["authors"][:6])); st.write(p["abstract"]); st.markdown(f"[Paper link]({p['url']})" + (f" | [PDF]({p['pdf']})" if p.get("pdf") else ""))
            except Exception as e: st.error(f"Search failed: {e}")
elif page == "Agent Execution":
    st.title("Agent Execution"); pend = ss.pop("pending", None)
    if pend:
        if len(pend["topic"]) < 4: st.error("Please enter a research topic (at least 4 characters) on the Home page.")
        else:
            box = st.empty(); init = dict(**pend, uploads=ss.uploads, status={a: "Pending" for a in core.AG}, log=[], attempts=0); box.markdown(status_table(init["status"]))
            for ev in core.build().stream(init, stream_mode="values"):
                ss.result = ev; box.markdown(status_table(ev.get("status", {}), ev.get("error")))
            R = ss.result
            if R.get("error"): st.error(f"Workflow stopped: {R['error']}")
            else: core.save(R); st.success("Research complete. See the other pages or Final Report.")
    elif R:
        st.markdown(status_table(R.get("status", {}), R.get("error")))
    else: st.info("No run yet.")
    if R:
        st.subheader("Execution log"); st.code("\n".join(R.get("log", [])))
        for k, lab in [("plan", "Planner output"), ("pool", "Discovery: papers retrieved"), ("analyses", "Analysis output"), ("comparison", "Comparison output"), ("gaps", "Gap output"), ("recs", "Recommendation output")]:
            if R.get(k):
                with st.expander(lab): st.json(R[k] if k != "pool" else [p["title"] for p in R[k]])
elif page == "Paper Analysis":
    st.subheader("Upload your own paper (PDF)"); f = st.file_uploader("PDF", type="pdf")
    if f and st.button("Extract text"):
        try:
            txt = core.pdf_text(f.read()); ss.uploads = [u for u in ss.uploads if u["title"] != f.name] + [dict(title=f.name, authors=["You"], abstract=txt[:1500], text=txt, date="", url="uploaded file", pdf=None, source="Upload")]
            st.success(f"Extracted {len(txt)} characters. It will be included in your next research run and in Q&A.")
        except Exception as e: st.error(f"Could not read PDF: {e}")
    st.title("Paper Analysis")
    for a in (R or {}).get("analyses", []):
        with st.expander(f"{a['title']} — basis: {a['basis']}"):
            for k in ("problem", "objectives", "methodology", "algorithms", "technologies", "dataset", "findings", "advantages", "limitations", "conclusion"): st.markdown(f"**{k.title()}:** {a.get(k)}")
    papers = (R or {}).get("papers", []) + [u for u in ss.uploads if u not in (R or {}).get("papers", [])]
    if papers:
        st.subheader("Ask about a paper"); p = st.selectbox("Paper", papers, format_func=lambda p: p["title"]); q = st.text_input("Question")
        if st.button("Ask") and q.strip():
            try: st.write(core.answer(q, [p]))
            except Exception as e: st.error(str(e))
elif page == "Paper Comparison":
    need_result(); st.title("Paper Comparison"); cm = R["comparison"]; st.dataframe(pd.DataFrame(cm.get("rows", [])), use_container_width=True)
    c1, c2 = st.columns(2); c1.write("**Similarities**"); [c1.write("- " + x) for x in cm.get("similarities", [])]; c2.write("**Differences**"); [c2.write("- " + x) for x in cm.get("differences", [])]
    df = pd.DataFrame(R["papers"]); df["year"] = df["date"].str[:4]
    a, b = st.columns(2); a.plotly_chart(px.bar(df.groupby("year").size().reset_index(name="papers"), x="year", y="papers", title="Papers by year", color_discrete_sequence=["#0B2A5B"]), use_container_width=True)
    b.plotly_chart(px.pie(df, names="source", title="Papers by source", color_discrete_sequence=["#0B2A5B", "#6C8EBF", "#B7C9E2"]), use_container_width=True)
elif page == "Research Gaps":
    need_result(); st.title("Research Gaps"); g = R["gaps"]
    st.subheader("Gaps supported by the papers"); [st.write(f"- {x.get('gap')} — *{x.get('evidence_paper')}*") for x in g.get("supported", [])]
    st.subheader("AI-generated hypotheses (not claimed by papers)"); [st.write("- " + x) for x in g.get("hypotheses", [])]
    st.subheader("Future directions"); [st.write("- " + x) for x in g.get("future_directions", [])]
elif page == "Recommendations":
    need_result(); st.title("Recommendations"); r = R["recs"]
    for k, lab in [("topics", "New research topics"), ("project_ideas", "Project ideas"), ("technologies", "Technologies and approaches")]:
        st.subheader(lab); [st.write("- " + x) for x in r.get(k, [])]
    st.subheader("Related papers (retrieved)"); [st.markdown(f"- [{p['title']}]({p['url']}) ({p['date'][:4]})") for p in r.get("related_papers", [])]
elif page == "Final Report":
    need_result(); st.title("Final Report")
    if not R.get("report"): st.warning("Report not generated (workflow stopped early).")
    else:
        for h, b in R["report"]: st.subheader(h); st.text(b)
        pdf = core.make_pdf("Research Report: " + R["topic"], R["report"]); csv = pd.DataFrame(R["comparison"].get("rows", [])).to_csv(index=False)
        c1, c2 = st.columns(2); c1.download_button("Download PDF", pdf, "research_report.pdf", "application/pdf"); c2.download_button("Download comparison CSV", csv, "comparison.csv", "text/csv")
elif page == "History":
    st.title("Research History")
    for i, t, ts, k in core.history():
        c1, c2 = st.columns([5, 1]); c1.write(f"**{t}** — {ts} — {k} papers"); c2.button("Open", key=f"o{i}", on_click=lambda i=i: go("Final Report", result=core.load(i)))
