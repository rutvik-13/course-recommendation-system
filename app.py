import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Course Compass | AI Recommendations", page_icon="🎓", layout="wide")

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
.hero h1 { font-size: clamp(30px,4vw,46px); margin:8px 0 10px; }
.hero p { color:#bac6df; max-width:720px; margin:0; font-size:15px; }
.metric { border:1px solid var(--line); background:rgba(17,27,49,.82); border-radius:16px; padding:16px 18px; }
.metric small { color:var(--muted); }
.metric strong { display:block; font-size:22px; color:#fff; margin-top:4px; }
.course-card { border:1px solid var(--line); background:linear-gradient(145deg,rgba(21,33,58,.96),rgba(13,21,38,.96)); border-radius:18px; padding:20px; margin:12px 0; }
.course-card h3 { margin:0 0 4px; font-size:20px; }
.course-meta { color:#aab7d2; font-size:13px; margin-bottom:12px; }
.score { display:inline-block; border:1px solid rgba(139,156,255,.35); background:rgba(139,156,255,.12); color:#c5ceff; padding:5px 10px; border-radius:30px; font-size:12px; font-weight:700; }
.pill { display:inline-block; color:#b8c7e7; background:rgba(148,163,184,.1); padding:5px 9px; border-radius:20px; margin:3px 4px 3px 0; font-size:12px; }
div[data-testid="stForm"] { border:1px solid var(--line); border-radius:18px; padding:22px; background:rgba(17,27,49,.72); }
.stButton>button, div[data-testid="stFormSubmitButton"]>button { background:linear-gradient(90deg,#7185ff,#9a83ff); color:white; border:0; border-radius:12px; font-weight:700; min-height:44px; }
.stButton>button:hover, div[data-testid="stFormSubmitButton"]>button:hover { border:0; color:white; filter:brightness(1.08); }
label, .stMarkdown, p, li { color:#d8e0f2; }
[data-testid="stSidebar"] { background:#0b1324; }
hr { border-color:var(--line); }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv("dataset.csv")
    required = {"student_stream","minimum_12th_percentage","recommended_interests",
                "recommended_skills","course_name","institution","eligibility",
                "fees_inr_per_year","career_opportunities","category","course_description"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    for column, default in {
        "minimum_10th_percentage": np.nan, "country": "", "state": "", "city": "",
        "source_url": "", "record_status": "legacy_unverified", "fee_basis": "Unverified"
    }.items():
        if column not in data.columns:
            data[column] = default
    data = data.dropna(subset=["course_name","student_stream"]).copy()
    data["minimum_12th_percentage"] = pd.to_numeric(data["minimum_12th_percentage"],errors="coerce").fillna(100)
    data["minimum_10th_percentage"] = pd.to_numeric(data["minimum_10th_percentage"],errors="coerce")
    data["fees_inr_per_year"] = pd.to_numeric(data["fees_inr_per_year"],errors="coerce")
    data = data[data["record_status"] == "verified_official_source"].copy()
    if data.empty:
        raise ValueError("No officially sourced Indian course records are available.")
    return data


def recommend_courses(data, stream, percentage, interests, skills,
                      tenth_percentage=0, yearly_budget=40000, top_n=5):
    profile = " ".join([stream, interests, skills]).strip().lower()
    course_text = (
        data["course_name"].fillna("") + " " +
        data["category"].fillna("") + " " +
        data["recommended_interests"].fillna("") + " " +
        data["recommended_skills"].fillna("") + " " +
        data["course_description"].fillna("") + " " +
        data["career_opportunities"].fillna("")
    ).str.lower()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    matrix = vectorizer.fit_transform(course_text.tolist() + [profile])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    results = data.copy()
    results["similarity"] = similarities
    stream_ok = results["student_stream"].fillna("").apply(
        lambda allowed: stream.lower() in [x.strip().lower() for x in allowed.split(",")]
    )
    tenth_cutoff = results["minimum_10th_percentage"]
    tenth_ok = tenth_cutoff.isna() | (tenth_cutoff <= float(tenth_percentage))
    twelfth_ok = results["minimum_12th_percentage"] <= float(percentage)
    eligible = stream_ok & tenth_ok & twelfth_ok
    if eligible.any():
        results = results.loc[eligible].copy()
        results["eligibility_note"] = "Meets listed stream and available 10th/12th percentage criteria"
    else:
        results = results.loc[stream_ok & tenth_ok].copy()
        if results.empty:
            return results
        results["eligibility_note"] = "Below listed 12th minimum percentage — verify alternative entry routes"
    results = results[
        results["fees_inr_per_year"].notna()
        & (results["fees_inr_per_year"] <= float(yearly_budget))
    ].copy()
    if results.empty:
        return results
    results["score"] = np.clip(results["similarity"] * 0.85 + (
        (results["minimum_12th_percentage"] <= float(percentage)).astype(float) * 0.15
    ), 0.0, 1.0)
    results = results.sort_values(["score","course_name"],ascending=[False,True])
    results = results.drop_duplicates(subset=["course_name"],keep="first")
    return results.head(top_n)

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load dataset.csv: {exc}")
    st.stop()

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-powered academic guidance</div>
  <h1>Find a course that fits your future.</h1>
  <p>Tell us about your stream, marks and interests. Course Compass uses TF-IDF and cosine similarity to match your profile with relevant study pathways.</p>
</div>
""", unsafe_allow_html=True)

m1,m2,m3 = st.columns(3)
for col, label, value in [(m1,"COURSE OFFERINGS",f"{df['course_name'].nunique()}"),(m2,"CATALOGUE RECORDS",f"{len(df):,}"),(m3,"RECOMMENDATIONS","Top 5")]:
    with col:
        st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>',unsafe_allow_html=True)

st.write("")
left,right = st.columns([1,1.45], gap="large")
with left:
    st.subheader("Your student profile")
    with st.form("student_profile"):
        stream = st.selectbox("12th standard stream",["Science","Commerce","Arts"])
        tenth_percentage = st.number_input("10th percentage",min_value=0.0,max_value=100.0,value=70.0,step=0.5)
        percentage = st.number_input("12th percentage",min_value=0.0,max_value=100.0,value=70.0,step=0.5)
        yearly_budget = st.number_input("Yearly budget (INR)",min_value=0,max_value=10000000,value=40000,step=1000,help="Maximum yearly amount; compared only with annual fees.")
        interests = st.multiselect("What are you interested in?",[
            "Technology","Programming","Data and analytics","Business","Accounting","Finance",
            "Marketing","Design and creativity","Healthcare","Biology","Science and research",
            "Teaching","Psychology","Media and journalism","Law and public policy",
            "Travel and hospitality","Agriculture","Environment","Social work","Engineering"
        ])
        custom_interest = st.text_input("Other interests (optional)",placeholder="e.g. entrepreneurship, robotics")
        skills = st.multiselect("Your current skills",[
            "Computer basics","Python","Mathematics","Communication","Writing","Creativity",
            "Problem solving","Accounting","Excel","Teamwork","Research","Drawing",
            "Biology","Physics","Chemistry","Leadership","Analytical thinking"
        ])
        custom_skills = st.text_input("Other skills (optional)",placeholder="e.g. video editing, public speaking")
        submitted = st.form_submit_button("✨ Find my top 5 courses",use_container_width=True)

    if submitted:
        if percentage <= 0:
            st.error("Please enter a percentage greater than 0.")
        elif not interests and not custom_interest.strip() and not skills and not custom_skills.strip():
            st.error("Select or enter at least one interest or skill so the system can personalize results.")
        else:
            st.session_state["recommendations"] = recommend_courses(
                df,stream,percentage,
                " ".join(interests + ([custom_interest.strip()] if custom_interest.strip() else [])),
                " ".join(skills + ([custom_skills.strip()] if custom_skills.strip() else [])),
                tenth_percentage=tenth_percentage, yearly_budget=yearly_budget
            )
            st.session_state["profile"] = (stream,tenth_percentage,percentage,yearly_budget)

with right:
    st.subheader("Your recommended pathways")
    if "recommendations" not in st.session_state:
        st.markdown("""
        <div class="course-card">
          <span class="score">READY WHEN YOU ARE</span>
          <h3>Your next step starts here.</h3>
          <p class="course-meta">Complete the profile and select Find my top 5 courses.</p>
          <p>Recommendations are ranked using your interests and skills, then checked against the course's listed stream and minimum marks.</p>
        </div>
        """,unsafe_allow_html=True)
        st.info("Tip: Add specific interests such as data analytics, accounting, design or healthcare for more relevant matches.")
    else:
        recs = st.session_state["recommendations"]
        stream_used, tenth_used, marks_used, budget_used = st.session_state["profile"]
        st.caption(f"Profile: {stream_used} • {tenth_used:.1f}% in 10th • {marks_used:.1f}% in 12th • Yearly budget ₹{budget_used:,.0f} • Ranked by content similarity")
        if recs.empty:
            st.warning("No officially sourced course matches your stream, listed marks criteria and yearly budget. Try increasing your annual budget or verify alternative admission routes with the institution.")
        for rank, (_, row) in enumerate(recs.iterrows(), start=1):
            score = min(100, max(0, float(row["score"])*100))
            st.markdown(f"""
            <div class="course-card">
              <div style="display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap">
                <span class="score">#{rank} MATCH · {score:.1f}%</span>
                <span class="course-meta">{row['category']} · {row['duration']}</span>
              </div>
              <h3>{row['course_name']}</h3>
              <div class="course-meta">{row['institution']} · {row['city']}, {row['state']} · {row['learning_mode']} learning</div>
              <p>{row['course_description']}</p>
              <p><b>Eligibility:</b> {row['eligibility']}</p>
              <p><b>Annual fees (INR):</b> ₹{row['fees_inr_per_year']:,.0f}</p>
              <p><b>Career opportunities:</b> {row['career_opportunities']}</p>
              <p><b>Eligibility check:</b> {row['eligibility_note']}</p>
              <p><b>Fee basis:</b> {row['fee_basis']}</p>
              <p><b>Official source:</b> <a href="{row['source_url']}" target="_blank">View admission/prospectus details</a></p>
            </div>
            """,unsafe_allow_html=True)
        st.caption("Match score is a relative similarity score, not an admission probability. Annual fees and eligibility are based on linked official sources; confirm current fees, subject requirements and admission notices with the institution.")

st.divider()
with st.expander("How does the recommendation engine work?"):
    st.markdown("""
    1. **Profile creation:** Your stream, interests and skills are combined into a student profile.
    2. **Text preparation:** Course descriptions, categories, skills, interests and careers are combined into searchable text.
    3. **TF-IDF:** Scikit-learn converts profile and course text into numerical vectors.
    4. **Cosine similarity:** The system measures how closely each course matches your profile.
    5. **Eligibility and budget filtering:** Stream, available 10th/12th cutoffs and the user-entered annual fee limit are checked before the best five distinct courses are displayed.

    This is a content-based recommendation prototype. It does not predict admission, guarantee employment or replace official counselling.
    """)
st.caption("Course Compass · Internship demonstration project · Built with Python, Pandas, NumPy, Scikit-learn and Streamlit")
