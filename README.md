# CareerPath AI – AI-Based Course Recommendation System

A beginner-friendly Streamlit project demonstrating content-based course recommendations for students exploring Indian higher education.

## Included files
- `app.py` – Streamlit dashboard and pages
- `recommendation.py` – eligibility filtering, TF-IDF, cosine similarity and weighted scoring
- `utils.py` – small formatting helpers
- `dataset.csv` – 600 unique institution-course catalogue candidates
- `requirements.txt` – Python dependencies
- `assets/` and `models/` – folders reserved for future enhancements

## Important dataset transparency
The CSV contains **600 unique rows** (30 real Indian institutions × 20 real course types). The institutions and course types are real, but the dataset does **not** claim that every course is offered at every listed institution. Each row is marked with a verification status requiring the student to confirm current campus-level availability on the linked official institution website. Fees are explicitly indicative estimates, not official fee quotes. Eligibility is only a preliminary screening heuristic; actual subject requirements, entrance tests, reservation rules and current admission notices vary. Salary is blank where reliable institution-specific data is unavailable. Do not use this catalogue as an official admissions source.

For a production-grade system, replace catalogue candidate rows with course offerings collected and checked from official prospectuses, and record source URLs and verification dates for each offering.

## Setup
Python 3.10 or newer is recommended.

### Windows
```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Recommendation method
1. Hard-filter rows where the student's 10th and 12th percentages satisfy the indicative thresholds and the stream is compatible.
2. Build TF-IDF vectors from course name, category, required skills and suitable interests.
3. Use cosine similarity between the student's selected profile terms and each course record.
4. Calculate weighted match factors: academic eligibility 25%, skills 20%, interests 25%, budget 20%, study mode 10%. TF-IDF is a small relevance adjustment.
5. Rank eligible institution-course candidates, keep the highest-scoring institution for each distinct course, and return up to five different courses.

The score is a guidance score, not a probability of admission or a guarantee of fit.

## Sample student profile
- 10th: 78%
- 12th: 72%
- Stream: Commerce
- Skills: Accounting, Excel, Communication
- Interests: Finance, Business, Accounting
- Total budget: ₹0–₹250,000
- Fee preference: Total

## Testing
Run:
```bash
python test_recommendation.py
```
This checks dataset size/uniqueness, valid scoring output and academic exclusion.

## Project limitations
- Current fees and admissions change each year.
- The current bundled dataset is a demonstration catalogue, not a verified course-by-course directory.
- Stream compatibility and minimum marks are indicative. Confirm eligibility on official pages.
- Salary is intentionally not fabricated.


### Recommendation diversity fix
The recommendation list now contains distinct `Course_Name` values. If the same course appears for multiple institutions, the system keeps the highest-scoring institution for that course, then fills the Top 5 with the next-best different courses. If fewer than five distinct courses pass eligibility, fewer than five results are shown.
