
"""Content-based course recommender for CareerPath AI."""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS = ["Course_ID","Course_Name","University_Name","State","City","Stream",
                    "Minimum_10th_Percentage","Minimum_12th_Percentage","Required_Skills",
                    "Suitable_Interests","Course_Category","Course_Duration","Study_Mode",
                    "Annual_Fees_INR","Total_Fees_INR","Eligibility","Career_Opportunities",
                    "Official_Website"]

def load_dataset(path="dataset.csv"):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))
    df = df.drop_duplicates(subset=["Course_ID"]).copy()
    for col in ["Minimum_10th_Percentage","Minimum_12th_Percentage","Annual_Fees_INR","Total_Fees_INR"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("")
    return df

def _tokens(value):
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip().lower() for x in value if str(x).strip()]
    return [x.strip().lower() for x in re.split(r"[,;]", str(value or "")) if x.strip()]

def recommend_courses(df, profile, top_n=5):
    """Hard eligibility filters first, then weighted TF-IDF/profile scoring."""
    if not 0 <= float(profile["tenth"]) <= 100 or not 0 <= float(profile["twelfth"]) <= 100:
        raise ValueError("Percentages must be between 0 and 100.")
    if float(profile["min_budget"]) < 0 or float(profile["max_budget"]) < 0:
        raise ValueError("Budget cannot be negative.")
    if float(profile["min_budget"]) > float(profile["max_budget"]):
        raise ValueError("Minimum budget cannot exceed maximum budget.")

    eligible = df[
        (df["Minimum_10th_Percentage"].fillna(101) <= float(profile["tenth"])) &
        (df["Minimum_12th_Percentage"].fillna(101) <= float(profile["twelfth"]))
    ].copy()
    stream = str(profile.get("stream","Other")).lower()
    eligible = eligible[
        eligible["Stream"].str.lower().isin(["any", stream]) |
        ((stream == "diploma") & eligible["Stream"].str.lower().isin(["science","any"]))
    ]
    if eligible.empty:
        return eligible

    user_skills = _tokens(profile.get("skills", []))
    user_interests = _tokens(profile.get("interests", []))
    docs = (eligible["Course_Name"] + " " + eligible["Course_Category"] + " " +
            eligible["Required_Skills"] + " " + eligible["Suitable_Interests"]).tolist()
    query = " ".join(user_skills + user_interests)
    if query.strip():
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(docs + [query])
        semantic = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    else:
        semantic = np.zeros(len(eligible))

    skill_scores, interest_scores, budget_scores = [], [], []
    for _, row in eligible.iterrows():
        req = set(_tokens(row["Required_Skills"]))
        ints = set(_tokens(row["Suitable_Interests"]))
        skill_scores.append(len(req.intersection(user_skills))/max(1,len(req)))
        interest_scores.append(len(ints.intersection(user_interests))/max(1,len(ints)))
        fee = row["Total_Fees_INR"] if str(profile.get("fee_preference","Total")).lower()=="total" else row["Annual_Fees_INR"]
        lo, hi = float(profile["min_budget"]), float(profile["max_budget"])
        if pd.isna(fee): budget_scores.append(0.5)
        elif lo <= fee <= hi: budget_scores.append(1.0)
        elif fee < lo: budget_scores.append(0.65)
        else: budget_scores.append(max(0.0, 1-(fee-hi)/max(hi,1)))
    study_pref = str(profile.get("study_mode","Any"))
    mode_scores = [1.0 if study_pref=="Any" or study_pref.lower() in str(x).lower() else 0.5
                   for x in eligible["Study_Mode"]]
    # Academic eligibility is satisfied for every row after the hard filter.
    scores = (0.25 + 0.20*np.array(skill_scores) + 0.25*np.array(interest_scores) +
              0.20*np.array(budget_scores) + 0.10*np.array(mode_scores))
    # TF-IDF is used as a small relevance adjustment, keeping the requested weighted factors dominant.
    scores = np.clip(scores + 0.10*semantic, 0, 1)
    eligible["Match_Percentage"] = (scores*100).round(1)
    eligible["Skill_Match"] = (np.array(skill_scores)*100).round(1)
    eligible["Interest_Match"] = (np.array(interest_scores)*100).round(1)
    eligible["Budget_Match"] = (np.array(budget_scores)*100).round(1)
    eligible["Why_Recommended"] = [
        "Eligible academically; " +
        ("skills align" if s>0 else "consider developing listed skills") + "; " +
        ("interests align" if i>0 else "interest match can be improved") + "; " +
        ("within selected budget" if b>=1 else "review fee estimate")
        for s,i,b in zip(skill_scores,interest_scores,budget_scores)
    ]
    # Rank institution-course candidates, then keep only the best institution
    # for each distinct course so the final list contains different courses.
    ranked = eligible.sort_values(
        ["Match_Percentage", "Interest_Match", "Skill_Match", "Budget_Match"],
        ascending=False,
        kind="mergesort"
    )
    unique_courses = ranked.drop_duplicates(subset=["Course_Name"], keep="first")
    return unique_courses.head(top_n).reset_index(drop=True)
