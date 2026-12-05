# Course Compass — AI-Based Course Recommendation System

A beginner-friendly Streamlit project for a 21-day college internship. It recommends five distinct course pathways using **content-based filtering**, **TF-IDF vectorization**, and **cosine similarity**.

## Project contents

- `app.py` — Streamlit interface and recommendation engine
- `dataset.csv` — 600 course-offering records, including stream, marks, interests, skills, eligibility, fees and career opportunities
- `requirements.txt` — Python dependencies

## Features

- Student profile: Science, Commerce or Arts; 12th percentage; interests; skills
- Top-five ranked course recommendations
- Course duration, institution, learning mode, indicative annual fees, eligibility and career opportunities
- Input validation and readable error messages
- Responsive dark interface
- Eligibility-aware ranking and duplicate-course removal

## Run locally (Windows)

1. Install **Python 3.10 or newer** from https://www.python.org/downloads/ . During installation, enable **Add Python to PATH**.
2. Extract the ZIP file.
3. Open the extracted `course_recommendation_system` folder.
4. Click the folder address bar, type `cmd`, and press Enter.
5. Run these commands one by one:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

6. Your browser should open at `http://localhost:8501`. If it does not, copy that address into Chrome.

### Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Permanently deploy online with GitHub + Streamlit Community Cloud

“Permanent” means a hosted public app URL that remains available while the repository and deployment comply with the hosting service's terms. Free hosting may sleep or have resource limits; it is not a guaranteed always-on production service.

1. Create or sign in to a GitHub account: https://github.com/
2. On GitHub, choose **New repository**. Name it `course-recommendation-system`. Choose **Public**, then create it.
3. Extract this ZIP on your computer. In the new GitHub repository, choose **Add file → Upload files**.
4. Upload `app.py`, `dataset.csv`, and `requirements.txt` from the extracted folder. You may also upload `README.md`.
5. Select **Commit changes**.
6. Open https://share.streamlit.io/ and sign in using GitHub.
7. Choose **Create app** / **Deploy an app**.
8. Select your repository `course-recommendation-system`, branch `main`, and main file path `app.py`.
9. Select **Deploy**. Wait for the build to finish.
10. Streamlit Community Cloud will provide a public URL similar to `https://your-app-name.streamlit.app`. Open it and test the form.

### Updating your deployed app

When you update files in the GitHub repository and commit the changes, Streamlit Community Cloud normally detects the commit and redeploys the app.

## Dataset fields

`record_id`, `student_stream`, `minimum_12th_percentage`, `recommended_interests`, `recommended_skills`, `course_name`, `institution`, `learning_mode`, `eligibility`, `fees_inr_per_year`, `duration`, `career_opportunities`, `category`, `course_description`.

The CSV contains 600 catalogue records. The catalogue is a curated demonstration dataset, not a verified live directory of colleges. Fees, eligibility and institution/course availability vary; verify all details directly with the institution before applying.

## How the ML recommendation works

1. The app combines the student's selected stream, interests and skills into a text profile.
2. Course name, category, interests, skills, description and career opportunities are combined into course text.
3. `TfidfVectorizer` from Scikit-learn converts the text into weighted numerical vectors.
4. `cosine_similarity` calculates how close each course is to the student's profile.
5. The app filters to matching stream and minimum percentage when possible, ranks the courses, and shows five distinct course names.

The displayed match score is a relative text-similarity score. It is **not** an admission probability, official eligibility decision, or job-placement guarantee.

## Troubleshooting

- **`streamlit` is not recognized:** activate the virtual environment and run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.
- **Dataset not found:** ensure `app.py` and `dataset.csv` are in the same folder.
- **Port already in use:** run `streamlit run app.py --server.port 8502`.
- **Deployment build error:** confirm `app.py`, `dataset.csv`, and `requirements.txt` are in the repository root and check the app logs in Streamlit Community Cloud.

## Suggested internship demonstration

Explain the input features, dataset columns, TF-IDF, cosine similarity, eligibility check, top-five output and limitations. You can demonstrate the same student profile with different interests to show how recommendations change.


## Update — December 2026

The existing dark Streamlit UI, interest/skills selections, TF-IDF, cosine-similarity
ranking and top-five output are retained.

Added inputs:
- 10th percentage (0–100), used only when a course record has a published minimum
  10th-percentage cutoff. Blank cutoff means the source did not publish one.
- Yearly budget in INR, default ₹40,000, compared only with `fees_inr_per_year`.

The original 610 CSV rows remain preserved and are marked `legacy_unverified`
because the uploaded project did not provide official sources for those institution
and fee details. They are not shown as verified recommendations.

New official-source records are based on:
- IGNOU July 2026 Common Prospectus:
  https://www.ignou.ac.in/viewFile/services/Common_Prospectus/common-prospectus-july-2026-V-L-1-1.pdf
- RK University admissions listing:
  https://admissions.rku.ac.in/rkuprograms/1

RK University annual fees are annualized from the published semester fee
(two semesters per academic year). Confirm current fees with the institution.

Run tests with `python test_recommendations.py`.
