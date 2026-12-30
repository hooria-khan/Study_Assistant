import streamlit as st
from datetime import date, timedelta
from study_assistant import CoordinatorAgent

st.set_page_config(page_title="Study Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run takes a few minutes)...")
def load_models():
    base = CoordinatorAgent()
    return base.llm, base.kb.embedder


def new_agent():
    # Models are shared; each user gets their own documents and scores.
    from study_assistant import KnowledgeBase
    llm, embedder = load_models()
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb.embedder, kb.chunks, kb.sources, kb.index = embedder, [], [], None
    return CoordinatorAgent(llm, kb)


if "agent" not in st.session_state:
    st.session_state.update(agent=new_agent(), quiz=[], results=None, summary="", chat=[], round=0)
s = st.session_state
agent = s.agent

with st.sidebar:
    st.header("Your notes")
    files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Process notes", type="primary", disabled=not files, use_container_width=True):
        try:
            with st.spinner("Reading and indexing..."):
                count = agent.kb.load(files)
            s.quiz, s.results, s.summary, s.chat = [], None, "", []
            st.success(f"Ready. {count} sections indexed.")
        except Exception as e:
            st.error(str(e))

st.title("📚 Multi-Agent AI Study Assistant")
ready = agent.kb.index is not None
if not ready:
    st.info("Upload your lecture notes in the sidebar and press Process notes.")

t1, t2, t3, t4 = st.tabs(["Ask", "Summary", "Quiz", "Study plan"])

with t1:
    for role, text in s.chat:
        st.chat_message(role).markdown(text)
    with st.form("ask", clear_on_submit=True):
        request = st.text_input("Ask a question, or say 'summarize my notes' or 'quiz me'")
        sent = st.form_submit_button("Send")
    if sent and request.strip():
        with st.spinner("Coordinator is working..."):
            task, out = agent.handle(request)
        if task == "quiz" and isinstance(out, list):
            s.quiz, s.results, s.round = out, None, s.round + 1
            out = f"I made {len(out)} questions. Open the Quiz tab."
        elif task == "ask" and isinstance(out, tuple):
            out = f"{out[0]}\n\n*Sources: {'; '.join(out[1])}*"
        s.chat += [("user", request), ("assistant", out)]
        st.rerun()

with t2:
    detail = st.radio("Length", ["short", "detailed"], horizontal=True)
    if st.button("Summarize notes", disabled=not ready):
        with st.spinner("Summarizing..."):
            s.summary = agent.summarizer.run(detail)
    if s.summary:
        st.markdown(s.summary)
        st.download_button("Download summary", s.summary, "summary.md")

with t3:
    c1, c2, c3 = st.columns(3)
    qtype = c1.selectbox("Type", ["mcq", "true_false", "short"],
                         format_func={"mcq": "Multiple choice", "true_false": "True or false", "short": "Short answer"}.get)
    n = c2.slider("Questions", 1, 10, 5)
    level = c3.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    topic = st.text_input("Topic (optional)")
    if st.button("Generate quiz", disabled=not ready):
        with st.spinner("Writing questions..."):
            s.quiz, s.results, s.round = agent.quiz.run(qtype, n, level, topic), None, s.round + 1
        if not s.quiz:
            st.warning("No valid questions were produced. Try again or change the topic.")
    if s.quiz:
        with st.form("quiz"):
            answers = []
            for i, q in enumerate(s.quiz):
                label, key = f"{i + 1}. {q['question']}", f"q{s.round}_{i}"
                if q["type"] == "short":
                    answers.append(st.text_area(label, key=key))
                else:
                    answers.append(st.radio(label, q["options"], index=None, key=key))
            submitted = st.form_submit_button("Submit answers", disabled=s.results is not None)
        if submitted:
            with st.spinner("Marking..."):
                s.results = [agent.evaluator.run(q, a) for q, a in zip(s.quiz, answers)]
            st.rerun()
    if s.results:
        graded = [r for r in s.results if r["score"] is not None]
        st.metric("Score", f"{sum(r['score'] for r in graded):g} / {sum(r['out_of'] for r in graded)}")
        for i, r in enumerate(s.results, 1):
            mark = "not graded" if r["score"] is None else f"{r['score']:g}/{r['out_of']}"
            st.write(f"**Question {i} ({mark}):** {r['feedback']}")

with t4:
    topics = st.text_area("Topics, one per line")
    exam = st.date_input("Exam date", date.today() + timedelta(7), min_value=date.today() + timedelta(1))
    hours = st.slider("Hours per day", 0.5, 8.0, 2.0, 0.5)
    if st.button("Make study plan"):
        try:
            plan, weak = agent.planner.run([t.strip() for t in topics.splitlines() if t.strip()], exam, hours)
            if weak:
                st.warning("Extra time given to weak topics: " + ", ".join(weak))
            st.dataframe(plan, hide_index=True, use_container_width=True)
        except ValueError as e:
            st.error(str(e))