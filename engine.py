"""Course Compass 2.0 - recommendation engine (no Streamlit code in here).

Pipeline: validate inputs -> eligibility filter -> yearly budget filter
          -> TF-IDF -> cosine similarity -> rank -> top 5.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STREAMS = ["Science", "Commerce", "Arts"]
NOT_VERIFIED = "Not verified"
NOT_APPLICABLE = "Not applicable"
DEFAULT_BUDGET = 40000
TOP_N = 5

REQUIRED_COLUMNS = [
    "College_Name", "State", "City", "Course_Name", "Stream",
    "Minimum_10th_Percentage", "Minimum_12th_Percentage",
    "Eligibility_Requirements", "Annual_Fees", "Course_Duration",
    "Career_Opportunities", "Course_Description", "Source_URL", "Last_Verified",
]


# ----------------------------------------------------------------- helpers
def format_inr(amount) -> str:
    """Format a number with Indian digit grouping, e.g. 125000 -> ₹1,25,000."""
    n = int(round(float(amount)))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return "₹" + ("-" if n < 0 else "") + s


def _text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NOT_VERIFIED
    s = str(value).strip()
    return s if s else NOT_VERIFIED


def is_unverified(value) -> bool:
    return _text(value).lower() == NOT_VERIFIED.lower()


def is_not_applicable(value) -> bool:
    return _text(value).lower() in {"not applicable", "n/a", "na"}


def to_number(value):
    """Return a float, or None if the value is not a plain number."""
    s = re.sub(r"[₹,\s%]", "", _text(value))
    try:
        number = float(s)
    except ValueError:
        return None
    return None if math.isnan(number) else number


# --------------------------------------------------------------- loading
def load_dataset(path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    data.columns = [c.strip() for c in data.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))
    data = data[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        data[col] = data[col].map(_text)
    data = data[~data["College_Name"].map(is_unverified)]
    data = data[~data["Course_Name"].map(is_unverified)]
    return data.reset_index(drop=True)


def dataset_report(df: pd.DataFrame) -> dict:
    """Counts used by the app banner and by validate_dataset.py."""
    return {
        "records": len(df),
        "colleges": df["College_Name"].nunique(),
        "verified_fees": int(df["Annual_Fees"].map(lambda v: to_number(v) is not None).sum()),
        "verified_stream": int((~df["Stream"].map(is_unverified)).sum()),
        "verified_12th": int(df["Minimum_12th_Percentage"].map(
            lambda v: to_number(v) is not None or is_not_applicable(v)).sum()),
        "with_source_url": int(df["Source_URL"].str.lower().str.startswith("http").sum()),
    }


# ------------------------------------------------------------ validation
def validate_inputs(p10, p12, stream, interest, skills, budget) -> list[str]:
    """Return a list of readable error messages (empty list = inputs are fine)."""
    errors = []
    for label, value in (("10th percentage", p10), ("12th percentage", p12)):
        try:
            v = float(value)
            ok = (not math.isnan(v)) and 0 <= v <= 100
        except (TypeError, ValueError):
            ok = False
        if not ok:
            errors.append(f"{label} must be a number between 0 and 100.")
    if stream not in STREAMS:
        errors.append("Please choose Science, Commerce or Arts as your 12th stream.")
    if not re.search(r"[A-Za-z]{2,}", str(interest or "")):
        errors.append("Please enter your Interest (for example: coding, accounting, teaching).")
    if not re.search(r"[A-Za-z]{2,}", str(skills or "")):
        errors.append("Please enter your Skills (for example: maths, communication, drawing).")
    try:
        b = float(budget)
        if math.isnan(b) or b <= 0:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("Yearly budget must be a positive amount in rupees (INR).")
    return errors


# ------------------------------------------------------ eligibility checks
# Each check returns (state, message); state is pass | fail | unverified | skip
def check_stream(required, student_stream):
    if is_unverified(required):
        return "unverified", "Stream requirement is not verified"
    options = [o.strip().lower() for o in re.split(r"[,;/]", _text(required)) if o.strip()]
    if any(o in {"any", "all", "any stream", "all streams"} for o in options):
        return "pass", "Open to students from any stream"
    if student_stream.lower() in options:
        return "pass", f"Your stream ({student_stream}) is accepted"
    return "fail", f"Needs {_text(required)} stream; you selected {student_stream}"


def check_percentage(required, student_pct, label):
    if is_not_applicable(required):
        return "skip", f"{label} marks are not part of this course's admission criteria"
    number = to_number(required)
    if number is None:
        return "unverified", f"Minimum {label} percentage is not verified"
    if float(student_pct) >= number:
        return "pass", f"Your {label} ({student_pct:g}%) meets the minimum ({number:g}%)"
    return "fail", f"Your {label} ({student_pct:g}%) is below the minimum ({number:g}%)"


def evaluate_eligibility(row, stream, p10, p12):
    checks = [
        check_stream(row["Stream"], stream),
        check_percentage(row["Minimum_12th_Percentage"], p12, "12th"),
        check_percentage(row["Minimum_10th_Percentage"], p10, "10th"),
    ]
    states = [s for s, _ in checks]
    reasons = [m for _, m in checks]
    if "fail" in states:
        return "not_eligible", reasons
    if "unverified" in states:
        return "unverified", reasons
    return "eligible", reasons


def check_budget(annual_fees, yearly_budget):
    fee = to_number(annual_fees)
    if fee is None or fee < 0:
        return "unverified", "Annual fee is not verified, so budget fit cannot be confirmed"
    if fee <= yearly_budget:
        return "within", f"{format_inr(fee)} per year is within your {format_inr(yearly_budget)} yearly budget"
    return "over", f"{format_inr(fee)} per year is above your {format_inr(yearly_budget)} yearly budget"


# ---------------------------------------------------------- recommending
@dataclass
class RecommendationResult:
    recommendations: pd.DataFrame
    unverified: pd.DataFrame
    funnel: dict
    message: str = ""
    notes: list = field(default_factory=list)


def _course_text(df):
    return (df["Course_Name"] + " " + df["Stream"].where(~df["Stream"].map(is_unverified), "") + " "
            + df["Course_Description"].where(~df["Course_Description"].map(is_unverified), "") + " "
            + df["Career_Opportunities"].where(~df["Career_Opportunities"].map(is_unverified), "")
            ).str.lower()


def recommend(df, stream, p10, p12, interest, skills, budget, top_n=TOP_N) -> RecommendationResult:
    """Run the full pipeline. Raises ValueError if the inputs are invalid."""
    errors = validate_inputs(p10, p12, stream, interest, skills, budget)
    if errors:
        raise ValueError(" ".join(errors))
    budget = float(budget)

    work = df.copy()
    elig = [evaluate_eligibility(r, stream, float(p10), float(p12)) for _, r in work.iterrows()]
    work["elig_status"] = [e[0] for e in elig]
    work["elig_reasons"] = [e[1] for e in elig]
    fee = [check_budget(v, budget) for v in work["Annual_Fees"]]
    work["fee_status"] = [f[0] for f in fee]
    work["fee_reason"] = [f[1] for f in fee]

    eligible = work[work["elig_status"] == "eligible"]
    in_budget = eligible[eligible["fee_status"] == "within"].copy()

    # Records with no proven failure but with unverified details: never recommended.
    pending = work[(work["elig_status"] != "not_eligible") & (work["fee_status"] != "over")
                   & ((work["elig_status"] == "unverified") | (work["fee_status"] == "unverified"))]

    funnel = {
        "total": len(work),
        "eligible": len(eligible),
        "within_budget": len(in_budget),
        "unverified": len(pending),
    }
    notes = []

    result_df = in_budget.iloc[0:0].assign(similarity=[])
    if not in_budget.empty:
        profile = " ".join([stream, interest, skills]).lower()
        texts = _course_text(in_budget).tolist()
        try:
            matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(texts + [profile])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        except ValueError:  # profile/courses contain no usable words
            sims = np.zeros(len(in_budget))
            notes.append("Your interests/skills had no words the system could compare, so courses are listed by fee.")
        in_budget["similarity"] = np.clip(sims, 0.0, 1.0)
        in_budget["_fee"] = in_budget["Annual_Fees"].map(to_number)
        result_df = (in_budget.sort_values(["similarity", "_fee", "Course_Name"], ascending=[False, True, True])
                     .drop(columns="_fee").head(top_n).reset_index(drop=True))
        if (result_df["similarity"] == 0).any():
            notes.append("Some courses share no keywords with your interests/skills; they are shown only because they fit your eligibility and budget.")

    message = ""
    if result_df.empty:
        over = eligible[eligible["fee_status"] == "over"]
        if not over.empty:
            cheapest = over["Annual_Fees"].map(to_number).min()
            message = (f"You are eligible for {len(over)} course(s), but none costs {format_inr(budget)} per year or less. "
                       f"The lowest verified annual fee among them is {format_inr(cheapest)}. "
                       "Try increasing your yearly budget, or explore scholarships and government colleges.")
        elif funnel["unverified"]:
            message = ("We could not confirm any course for you because the dataset does not yet hold verified "
                       "eligibility or fee details for the matching records. Please check the official college website.")
        else:
            message = ("No course in the dataset matches your stream and marks. "
                       "Try a different stream, or explore other entry routes and diplomas.")
    elif len(result_df) < top_n:
        notes.append(f"Only {len(result_df)} course(s) met every check, so only those are shown.")

    unverified = pending.copy()
    if not unverified.empty:
        profile = " ".join([stream, interest, skills]).lower()
        try:
            m = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(
                _course_text(unverified).tolist() + [profile])
            unverified["similarity"] = cosine_similarity(m[-1], m[:-1]).ravel()
        except ValueError:
            unverified["similarity"] = 0.0
        unverified = unverified.sort_values(["similarity", "Course_Name"], ascending=[False, True]).reset_index(drop=True)

    return RecommendationResult(result_df, unverified, funnel, message, notes)
