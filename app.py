"""Course Compass 2.0 - Streamlit interface. Recommendation logic lives in engine.py."""
from html import escape
from pathlib import Path

import streamlit as st

from engine import (DEFAULT_BUDGET, STREAMS, dataset_report, format_inr, load_dataset,
                    recommend, validate_inputs)

st.set_page_config(page_title="Course Compass 2.0 | Indian Course Recommendations", page_icon="🎓", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#eef2ff; --muted:#9aa8c7; --panel:#111b31; --line:rgba(148,163,184,.16); --accent:#8b9cff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(circle at 12% 0%, #1b2b50 0, #0a1020 42%, #070b15 100%); color:var(--ink); }
.block-container { max-width:1180px; padding-top:2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#f4f6ff !important; }
.hero { padding:30px 32px; border:1px solid var(--line); border-radius:24px; background:linear-gradient(120deg,rgba(40,58,100,.92),rgba(17,27,49,.88)); margin-bottom:24px; }
.eyebrow { color:#aab8ff; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:700; }
.hero h1 { font-size: clamp(28px,4vw,44px); margin:8px 0 10px; }
.hero p { color:#bac6df; max-width:760px; margin:0; font-size:15px; }
.metric { border:1px solid var(--line); background:rgba(17,27,49,.82); border-radius:16px; padding:14px 16px; }
.metric small { color:var(--muted); }
.metric strong { display:block; font-size:22px; color:#fff; margin-top:4px; }
.course-card { border:1px solid var(--line); background:linear-gradient(145deg,rgba(21,33,58,.96),rgba(13,21,38,.96)); border-radius:18px; padding:20px; margin:12px 0; }
.course-card.muted { opacity:.88; border-style:dashed; }
.course-card h3 { margin:0 0 4px; font-size:20px; }
.course-meta { color:#aab7d2; font-size:13px; margin-bottom:10px; }
.score { display:inline-block; border:1px solid rgba(139,156,255,.35); background:rgba(139,156,255,.12); color:#c5ceff; padding:5px 10px; border-radius:30px; font-size:12px; font-weight:700; }
.fee { display:inline-block; color:#9ff0c2; background:rgba(60,200,130,.12); border:1px solid rgba(60,200,130,.3); padding:5px 10px; border-radius:30px; font-size:12px; font-weight:700; margin-left:6px; }
.why { margin:6px 0 0; padding-left:18px; color:#c9d4ec; font-size:13.5px; }
.course-card a { color:#aab8ff; word-break:break-all; }
div[data-testid="stForm"] { border:1px solid var(--line); border-radius:18px; padding:22px; background:rgba(17,27,49,.72); }
.stButton>button, div[data-testid="stFormSubmitButton"]>button { background:linear-gradient(90deg,#7185ff,#9a83ff); color:white; border:0; border-radius:12px; font-weight:700; min-height:44px; }
.stButton>button:hover, div[data-testid="stFormSubmitButton"]>button:hover { border:0; color:white; filter:brightness(1.08); }
label, .stMarkdown, p, li { color:#d8e0f2; }
hr { border-color:var(--line); }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_dataset(Path(__file__).parent / "dataset.csv")


def safe_link(url: str) -> str:
    if url.lower().startswith(("http://", "https://")):
        u = escape(url, quote=True)
        return f'<a href="{u}" target="_blank" rel="noopener noreferrer">{u}</a>'
    return "Not verified"


def money(value) -> str:
    try:
        return format_inr(float(str(value).replace(",", "").replace("₹", "")))
    except ValueError:
        return "Not verified"


def card(row, rank=None, muted=False):
    e = lambda k: escape(str(row[k]))
    reasons = "".join(f"<li>{escape(r)}</li>" for r in row["elig_reasons"] + [row["fee_reason"]])
    badge = (f'<span class="score">#{rank} · Similarity score {row["similarity"]*100:.0f}/100</span>'
             if rank else '<span class="score">NOT YET RECOMMENDED · details unverified</span>')
    st.markdown(f"""
    <div class="course-card {'muted' if muted else ''}">
      <div>{badge}<span class="fee">{escape(money(row['Annual_Fees']))} per year</span></div>
      <h3 style="margin-top:12px">{e('Course_Name')}</h3>
      <div class="course-meta">{e('College_Name')} · {e('City')}, {e('State')} · Duration: {e('Course_Duration')}</div>
      <p><b>Eligibility requirements:</b> {e('Eligibility_Requirements')}</p>
      <p><b>Why this result:</b></p><ul class="why">{reasons}</ul>
      <p style="margin-top:10px"><b>Career opportunities:</b> {e('Career_Opportunities')}</p>
      <p><b>Source:</b> {safe_link(str(row['Source_URL']))} · Last verified: {e('Last_Verified')}</p>
    </div>""", unsafe_allow_html=True)


try:
    df = get_data()
except Exception as exc:
    st.error(f"Could not load dataset.csv: {exc}")
    st.stop()
report = dataset_report(df)

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-powered academic guidance · Version 2.0</div>
  <h1>Find an Indian course that fits your marks, budget and interests.</h1>
  <p>Enter your marks, stream, interests, skills and yearly budget. Course Compass first checks eligibility and fees,
  then uses TF-IDF and cosine similarity to rank the courses that remain.</p>
</div>
""", unsafe_allow_html=True)

cols = st.columns(4)
for col, label, value in [(cols[0], "COURSE-COLLEGE RECORDS", f"{report['records']:,}"),
                          (cols[1], "INDIAN COLLEGES", f"{report['colleges']:,}"),
                          (cols[2], "RECORDS WITH VERIFIED FEES", f"{report['verified_fees']:,}"),
                          (cols[3], "RECOMMENDATIONS", "Up to 5")]:
    col.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>', unsafe_allow_html=True)

if report["verified_fees"] < report["records"]:
    st.warning(f"Only {report['verified_fees']} of {report['records']} records have a verified annual fee. "
               "Courses with unverified fees are never recommended as 'within budget'.")

st.write("")
left, right = st.columns([1, 1.5], gap="large")

with left:
    st.subheader("Your student profile")
    with st.form("student_profile"):
        p10 = st.number_input("10th percentage", min_value=0.0, max_value=100.0, value=60.0, step=0.5,
                              help="Your Class 10 result as a percentage (0–100).")
        p12 = st.number_input("12th percentage", min_value=0.0, max_value=100.0, value=60.0, step=0.5,
                              help="Your Class 12 result as a percentage (0–100).")
        stream = st.selectbox("12th stream", STREAMS)
        interest = st.text_input("Interest", placeholder="e.g. coding, accounting, teaching, design")
        skills = st.text_input("Skills", placeholder="e.g. mathematics, communication, drawing")
        budget = st.number_input("Yearly budget (₹ per year)", min_value=0.0, value=float(DEFAULT_BUDGET),
                                 step=1000.0, help="What you can pay per YEAR, not for the whole course.")
        submitted = st.form_submit_button("Find My Best Courses", use_container_width=True)

    if submitted:
        errors = validate_inputs(p10, p12, stream, interest, skills, budget)
        if errors:
            st.session_state.pop("result", None)
            for err in errors:
                st.error(err)
        else:
            with st.spinner("Checking eligibility, budget and matching your interests..."):
                st.session_state["result"] = recommend(df, stream, p10, p12, interest, skills, budget)
                st.session_state["profile"] = (stream, p10, p12, budget)

with right:
    st.subheader("Your recommended courses")
    result = st.session_state.get("result")
    if result is None:
        st.markdown("""
        <div class="course-card"><span class="score">READY WHEN YOU ARE</span>
        <h3 style="margin-top:12px">Your next step starts here.</h3>
        <p>Fill in the form and press <b>Find My Best Courses</b>. We check, in order: your eligibility, your yearly
        budget, and then how closely each course matches your interests and skills.</p></div>
        """, unsafe_allow_html=True)
    else:
        stream_u, p10_u, p12_u, budget_u = st.session_state["profile"]
        f = result.funnel
        st.caption(f"{stream_u} · 10th {p10_u:g}% · 12th {p12_u:g}% · budget {format_inr(budget_u)} per year")
        st.caption(f"Funnel: {f['total']} records → {f['eligible']} eligible → {f['within_budget']} within budget "
                   f"→ {len(result.recommendations)} shown. {f['unverified']} more could not be confirmed (unverified details).")
        if result.recommendations.empty:
            st.warning(result.message)
        for rank, (_, row) in enumerate(result.recommendations.iterrows(), start=1):
            card(row, rank)
        for note in result.notes:
            st.info(note)
        if not result.unverified.empty:
            with st.expander(f"Courses we could not confirm ({len(result.unverified)}) — check the official website"):
                st.caption("These are NOT recommendations. Eligibility or fee details are 'Not verified' in the dataset.")
                for _, row in result.unverified.head(10).iterrows():
                    card(row, None, muted=True)
        st.caption("The similarity score (0–100) only measures how many words your interests and skills share with a "
                   "course description. It is not accuracy, an admission chance or a job guarantee. Always confirm "
                   "fees and eligibility on the college's official website.")

st.divider()
with st.expander("How does the recommendation engine work?"):
    st.markdown("""
    1. **Validate:** marks must be 0–100, interests and skills must be filled in, budget must be above ₹0.
    2. **Eligibility filter:** stream, 12th marks and 10th marks are checked against each course. 10th marks are used
       only for courses whose admission rules need them.
    3. **Yearly budget filter:** your yearly budget is compared with the course's *annual* fee (never the total fee).
       Unverified fees are never treated as affordable.
    4. **TF-IDF + cosine similarity:** your stream, interests and skills are compared with each remaining course's
       name, description and careers.
    5. **Rank:** the best five by similarity score are shown. If fewer than five qualify, only those are shown.
    """)
st.caption("Course Compass 2.0 · Built with Python, Pandas, NumPy, Scikit-learn and Streamlit")
