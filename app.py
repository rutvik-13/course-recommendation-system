
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from recommendation import load_dataset, recommend_courses
from utils import money, safe_options

st.set_page_config(page_title="CareerPath AI", page_icon="🎓", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#071426 0%,#0b1d35 55%,#102b4b 100%); color:#eef5ff;}
section[data-testid="stSidebar"] {background:#08172a;}
div[data-testid="stMetric"] {background:#112944;border:1px solid #24496d;padding:18px;border-radius:14px;}
.block-container {padding-top:2rem; max-width:1400px;}
h1,h2,h3 {color:#f3f8ff;}
div.stButton>button {background:#2478df;color:white;border:0;border-radius:9px;}
.small-note {color:#a9bfd8;font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

DATA_PATH=Path(__file__).parent/"dataset.csv"
try:
    data=load_dataset(DATA_PATH)
except Exception as exc:
    st.error(f"Could not load dataset.csv: {exc}")
    st.stop()

if "profile" not in st.session_state: st.session_state.profile=None
if "results" not in st.session_state: st.session_state.results=pd.DataFrame()

st.sidebar.title("🎓 CareerPath AI")
st.sidebar.caption("Find a course path that fits you")
page=st.sidebar.radio("Navigation",["Home Dashboard","Student Profile","Course Recommendations","Explore Indian Universities","Explore Courses","About Project"])
st.sidebar.markdown("---")
st.sidebar.metric("Catalogue records",f"{len(data):,}")
st.sidebar.caption("Catalogue candidates; confirm each offering with the institution.")

if page=="Home Dashboard":
    st.title("CareerPath AI")
    st.subheader("Your next step starts with the right course.")
    a,b,c=st.columns(3)
    a.metric("Catalogue records",f"{len(data):,}")
    b.metric("Institutions listed",data["University_Name"].nunique())
    c.metric("States represented",data["State"].nunique())
    st.markdown("### Explore the Indian education catalogue")
    left,right=st.columns(2)
    with left:
        cat=data["Course_Category"].value_counts().rename_axis("Category").reset_index(name="Records")
        st.plotly_chart(px.pie(cat,names="Category",values="Records",hole=.48,title="Course category distribution"),use_container_width=True)
    with right:
        states=data.groupby("State")["University_Name"].nunique().sort_values(ascending=False).reset_index(name="Institutions")
        st.plotly_chart(px.bar(states,x="State",y="Institutions",title="Institutions by state"),use_container_width=True)
    st.info("Important: this demonstration catalogue contains real institution names and common course names, but individual course availability, fees and admission rules are not officially verified. Always confirm on the institution website.")

elif page=="Student Profile":
    st.title("Student Profile")
    st.write("Enter your academic details, interests and budget.")
    with st.form("student_form"):
        x,y=st.columns(2)
        with x:
            tenth=st.number_input("10th percentage",0.0,100.0,70.0,0.5)
            twelfth=st.number_input("12th percentage",0.0,100.0,65.0,0.5)
            stream=st.selectbox("12th stream",["Science","Commerce","Arts","Diploma","Other"])
            qualification=st.selectbox("Current qualification",["10th","12th","Diploma","Undergraduate"])
        with y:
            skills=st.multiselect("Your skills",["Python","Computer basics","Logical reasoning","Mathematics","Physics","Statistics","Communication","Teamwork","Accounting","Excel","Numeracy","Creativity","Visual design","Biology","Chemistry","Writing","Empathy","Problem solving","Programming","Reading"])
            interests=st.multiselect("Your interests",["Technology","Software","AI","Data","Engineering","Business","Management","Finance","Investment","Accounting","Economics","Literature","Writing","Psychology","Design","Art","Agriculture","Environment","Healthcare","Hospitality","Law","Teaching","Research","Media"])
            min_budget=st.number_input("Minimum budget (INR)",min_value=0,value=0,step=5000)
            max_budget=st.number_input("Maximum budget (INR)",min_value=0,value=300000,step=5000)
            fee_preference=st.selectbox("Budget applies to",["Total","Annual"])
            study_mode=st.selectbox("Study mode preference",["Any","On-campus","Online","Hybrid"])
        submitted=st.form_submit_button("Save student profile")
        if submitted:
            if min_budget>max_budget: st.error("Minimum budget must not exceed maximum budget.")
            elif not skills and not interests: st.warning("Select at least one skill or interest for a more useful match.")
            else:
                st.session_state.profile=dict(tenth=tenth,twelfth=twelfth,stream=stream,qualification=qualification,skills=skills,interests=interests,min_budget=min_budget,max_budget=max_budget,fee_preference=fee_preference,study_mode=study_mode)
                st.success("Profile saved. Open Course Recommendations.")

elif page=="Course Recommendations":
    st.title("Your Top Course Recommendations")
    if not st.session_state.profile:
        st.warning("Please complete and save your Student Profile first.")
    else:
        if st.button("Generate Top 5 recommendations"):
            try:
                st.session_state.results=recommend_courses(data,st.session_state.profile,5)
            except Exception as e: st.error(str(e))
        res=st.session_state.results
        if not res.empty:
            st.caption("Match score is a guidance score, not an admission probability. Fees and availability are indicative/unverified.")
            for i,r in res.iterrows():
                with st.container(border=True):
                    st.subheader(f"{i+1}. {r.Course_Name}")
                    st.write(f"**{r.University_Name}** · {r.City}, {r.State}")
                    st.progress(float(r.Match_Percentage)/100,text=f"Match: {r.Match_Percentage}%")
                    p,q,w=st.columns(3)
                    p.metric("Annual fees (indicative)",money(r.Annual_Fees_INR))
                    q.metric("Total fees (indicative)",money(r.Total_Fees_INR))
                    w.metric("Duration",r.Course_Duration)
                    st.write("**Eligibility:**",r.Eligibility)
                    st.write("**Skills listed:**",r.Required_Skills)
                    st.write("**Career pathways:**",r.Career_Opportunities)
                    st.write("**Why recommended:**",r.Why_Recommended)
                    st.write("**Verification:**",r.Verification_Status)
                    st.markdown(f"[Official institution website]({r.Official_Website})")
            st.download_button("Download recommendations as CSV",res.to_csv(index=False).encode("utf-8-sig"),"careerpath_recommendations.csv","text/csv")
            st.subheader("Compare recommendations")
            cols=[c for c in ["Course_Name","University_Name","State","Match_Percentage","Annual_Fees_INR","Total_Fees_INR","Course_Duration"] if c in res]
            st.dataframe(res[cols],use_container_width=True,hide_index=True)
        elif st.session_state.results.empty:
            st.info("Click Generate Top 5 recommendations to see your matches.")
        else:
            st.warning("No courses passed the current academic and stream screening. Review your stream and marks, or check official eligibility rules.")

elif page=="Explore Indian Universities":
    st.title("Explore Indian Institutions")
    states=["All"]+safe_options(data["State"])
    selected=st.selectbox("Filter by state",states)
    view=data if selected=="All" else data[data.State==selected]
    st.metric("Institutions in selection",view.University_Name.nunique())
    unis=view[["University_Name","State","City","Official_Website"]].drop_duplicates().sort_values(["State","University_Name"])
    st.dataframe(unis,use_container_width=True,hide_index=True)
    st.caption("A listed institution is real; this catalogue does not certify that every course below is offered there.")

elif page=="Explore Courses":
    st.title("Explore Courses")
    s1,s2,s3=st.columns(3)
    search=s1.text_input("Search course name")
    cat=s2.selectbox("Category",["All"]+safe_options(data["Course_Category"]))
    state=s3.selectbox("State",["All"]+safe_options(data["State"]))
    fee=st.slider("Maximum indicative total fee (INR)",0,1000000,1000000,10000)
    view=data.copy()
    if search: view=view[view.Course_Name.str.contains(search,case=False,na=False)]
    if cat!="All": view=view[view.Course_Category==cat]
    if state!="All": view=view[view.State==state]
    view=view[view.Total_Fees_INR.fillna(10**12)<=fee]
    st.write(f"Showing {len(view):,} catalogue records")
    st.dataframe(view[["Course_Name","University_Name","State","City","Course_Category","Annual_Fees_INR","Total_Fees_INR","Course_Duration","Official_Website"]],use_container_width=True,hide_index=True)

else:
    st.title("About CareerPath AI")
    st.markdown("""
**CareerPath AI** is a beginner-friendly educational recommendation-system demonstration.

**Machine learning workflow**
1. Clean and validate the CSV catalogue with Pandas.
2. Convert course descriptions, skills and interests into TF-IDF vectors.
3. Compare the student profile with course records using cosine similarity.
4. Apply hard academic screening, then a weighted suitability score.
5. Display and export the best five eligible catalogue matches.

**Important data limitation:** this bundled dataset combines real Indian institution identities and real course types into 600 unique catalogue candidates. It is not an official admissions database: exact course-campus availability, current eligibility, fees and admission modes require verification from the linked institution's current prospectus. No salary figures are invented; unavailable salary data is left blank.
""")
    st.code("pip install -r requirements.txt\nstreamlit run app.py",language="bash")
