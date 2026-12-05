# AI Research Paper Analysis Agent
Multi-agent (LangGraph) Streamlit app: Planner > Discovery > Analysis > Comparison > Gap > Recommendation > Report. Sources: arXiv + OpenAlex. LLM: Groq (free key). History: SQLite.
## Run locally
pip install -r requirements.txt; set GROQ_API_KEY (see .env.example); streamlit run app.py
## Secrets
Never commit keys. On Streamlit Community Cloud: App > Settings > Secrets > `GROQ_API_KEY = "gsk_..."`.
## Deploy
Push this folder to a public GitHub repo > share.streamlit.io > New app > pick repo, branch main, file app.py > Deploy. Updating: commit to GitHub; the app redeploys.
Note: history.db on free hosting can reset when the app restarts.
