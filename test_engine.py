"""Tests for Course Compass 2.0.

The colleges below are FAKE test fixtures (names start with 'Test College').
They exist only to exercise the logic and are never part of dataset.csv.
"""
import pandas as pd
import pytest

from engine import REQUIRED_COLUMNS, format_inr, load_dataset, recommend, validate_inputs


def rec(college, course, stream, m10, m12, fee, desc, careers="Analyst"):
    return dict(College_Name=college, State="Gujarat", City="Vadodara", Course_Name=course, Stream=stream,
                Minimum_10th_Percentage=m10, Minimum_12th_Percentage=m12,
                Eligibility_Requirements="Test rule", Annual_Fees=fee, Course_Duration="3 years",
                Career_Opportunities=careers, Course_Description=desc,
                Source_URL="https://example.edu/test", Last_Verified="2026-01-01")


@pytest.fixture
def df():
    return pd.DataFrame([
        rec("Test College A", "B.Sc. Computer Science", "Science", "Not applicable", "50", "30000",
            "programming python software coding computers", "Software developer"),
        rec("Test College B", "B.Sc. Biology", "Science", "Not applicable", "55", "20000",
            "biology laboratory research life science", "Lab technician"),
        rec("Test College C", "B.Com Accounting", "Commerce", "Not applicable", "45", "15000",
            "accounting taxation finance business", "Accountant"),
        rec("Test College D", "BBA", "Commerce,Arts,Science", "Not applicable", "50", "35000",
            "management marketing business entrepreneurship", "Manager"),
        rec("Test College E", "B.A. Psychology", "Arts", "Not applicable", "40", "12000",
            "psychology counselling behaviour teaching", "Counsellor"),
        rec("Test College F", "Diploma in Engineering", "Any", "50", "Not applicable", "25000",
            "engineering mechanical drawing workshop", "Technician"),
        rec("Test College G", "B.Sc. Physics Honours", "Science", "Not applicable", "85", "28000",
            "physics mathematics research", "Researcher"),
        rec("Test College H", "B.Des Design", "Any", "Not applicable", "50", "250000",
            "design creativity drawing", "Designer"),
        rec("Test College I", "B.Sc. Data", "Science", "Not applicable", "50", "Not verified",
            "data analytics python statistics", "Data analyst"),
        rec("Test College J", "BCA", "Not verified", "Not applicable", "50", "30000",
            "computer applications programming", "Developer"),
    ])


def names(result):
    return list(result.recommendations["Course_Name"])


# 1-3: valid students at the default Rs 40,000 budget
def test_science_student(df):
    r = recommend(df, "Science", 70, 70, "coding computers", "python maths", 40000)
    assert 1 <= len(r.recommendations) <= 5
    assert r.recommendations.iloc[0]["Course_Name"] == "B.Sc. Computer Science"
    assert (r.recommendations["Stream"].isin(["Science", "Commerce,Arts,Science", "Any"])).all()
    assert (r.recommendations["Annual_Fees"].astype(float) <= 40000).all()
    assert r.recommendations["similarity"].is_monotonic_decreasing


def test_commerce_student(df):
    r = recommend(df, "Commerce", 72, 68, "accounting finance", "excel maths", 40000)
    assert r.recommendations.iloc[0]["Course_Name"] == "B.Com Accounting"
    assert "B.Sc. Computer Science" not in names(r)  # wrong stream


def test_arts_student(df):
    r = recommend(df, "Arts", 65, 60, "psychology counselling", "communication writing", 40000)
    assert r.recommendations.iloc[0]["Course_Name"] == "B.A. Psychology"


# 4: marks below a course's real requirement
def test_marks_below_requirement(df):
    r = recommend(df, "Science", 70, 60, "physics mathematics", "research", 40000)
    assert "B.Sc. Physics Honours" not in names(r)  # needs 85%


def test_10th_marks_only_used_where_required(df):
    low10 = recommend(df, "Science", 35, 70, "engineering", "drawing", 40000)
    assert "Diploma in Engineering" not in names(low10)           # requires 10th >= 50
    assert "B.Sc. Computer Science" in names(
        recommend(df, "Science", 35, 70, "coding", "python", 40000))  # 10th not applicable
    ok10 = recommend(df, "Science", 55, 40, "engineering", "drawing", 40000)
    assert "Diploma in Engineering" in names(ok10)                 # 12th not applicable


# 5: very low budget
def test_very_low_budget(df):
    r = recommend(df, "Commerce", 70, 70, "accounting", "excel", 13000)
    assert names(r) == []  # cheapest eligible course is Rs 15,000
    assert "increas" in r.message.lower()
    assert "₹15,000" in r.message


# 6: invalid percentages
@pytest.mark.parametrize("p10,p12", [(-1, 60), (60, 101), ("abc", 60), (60, None), (float("nan"), 60)])
def test_invalid_percentage(df, p10, p12):
    assert validate_inputs(p10, p12, "Science", "coding", "python", 40000)
    with pytest.raises(ValueError):
        recommend(df, "Science", p10, p12, "coding", "python", 40000)


# 7: empty interest / skills
@pytest.mark.parametrize("interest,skills", [("", "python"), ("coding", ""), ("   ", "python"), ("coding", None), ("123", "python")])
def test_empty_interest_or_skills(df, interest, skills):
    assert validate_inputs(60, 60, "Science", interest, skills, 40000)


# 8: nothing within budget at all
def test_no_course_within_budget(df):
    r = recommend(df, "Science", 90, 90, "design", "drawing", 5000)
    assert r.recommendations.empty and r.message
    assert r.funnel["within_budget"] == 0


@pytest.mark.parametrize("budget", [0, -5, "x", None, float("nan")])
def test_invalid_budget(budget):
    assert validate_inputs(60, 60, "Science", "coding", "python", budget)


# Honesty rules
def test_unverified_fee_never_recommended(df):
    r = recommend(df, "Science", 90, 90, "data analytics python", "statistics", 10_000_000)
    assert "B.Sc. Data" not in names(r)
    assert "B.Sc. Data" in list(r.unverified["Course_Name"])


def test_unverified_stream_never_recommended(df):
    r = recommend(df, "Science", 90, 90, "computer applications", "programming", 40000)
    assert "BCA" not in names(r)


def test_fewer_than_five_shown_without_padding(df):
    r = recommend(df, "Arts", 60, 60, "psychology", "writing", 40000)
    assert len(r.recommendations) < 5
    assert any("Only" in n for n in r.notes)


def test_stopword_only_profile_does_not_crash(df):
    r = recommend(df, "Science", 70, 70, "the and", "of the", 40000)
    assert len(r.recommendations) >= 1


def test_exact_budget_boundary(df):
    r = recommend(df, "Commerce", 70, 70, "accounting", "excel", 15000)
    assert "B.Com Accounting" in names(r)


# Dataset / formatting
def test_shipped_dataset_loads_and_has_no_unverified_fee_claims():
    data = load_dataset("dataset.csv")
    assert list(data.columns) == REQUIRED_COLUMNS
    r = recommend(data, "Commerce", 80, 80, "accounting", "maths", 40000)
    assert r.recommendations.empty  # nothing verified yet -> nothing recommended
    assert r.message


@pytest.mark.parametrize("n,s", [(40000, "₹40,000"), (125000, "₹1,25,000"), (999, "₹999"), (1000000, "₹10,00,000")])
def test_format_inr(n, s):
    assert format_inr(n) == s
