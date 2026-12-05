# Course Compass 2.0 — AI-Based Indian Course Recommendation System

Upgrade of the original Course Compass project. Same stack (Python, Streamlit, Pandas, NumPy, Scikit-learn, CSV,
TF-IDF, cosine similarity) and the same look, now with Indian courses, a 10th/12th/stream/budget form, rule-based
eligibility checks and a **yearly** budget filter.

## ⚠️ Read this first: dataset status

The v1 dataset (`legacy/dataset_v1_synthetic.csv`) used 10 made-up institutions, so it could not satisfy the
"real Indian colleges only, nothing invented" rule. It is kept in `legacy/` for reference and is **not used**.

The new `dataset.csv` contains **11 records** for two real institutions (Maharaja Sayajirao University of Baroda;
IGNOU). Only the course *availability* is recorded. Fees, marks cut-offs, stream rules, duration and verification
dates are **"Not verified"**, because third-party fee websites disagreed with each other (for example, MSU Baroda
B.Com annual fees appeared as anywhere from about ₹5,000 to ₹48,000 depending on the page) and no official fee
notice could be retrieved. The 500-record target was **not** reached, and no numbers were guessed to hit it.

Consequence: until you add verified rows, the app will (correctly) not recommend anything. It explains why on
screen. `Course_Description` and `Career_Opportunities` are general descriptive text written for matching, not
copied from college brochures.

### Filling in the dataset (this is the main remaining task)
1. Open the college's official website, admission brochure or prospectus, or an official government source
   (e.g. a university fee notification, state admission portal).
2. Edit the row in `dataset.csv`. Rules per column:
   - `Stream`: `Science`, `Commerce`, `Arts`, a comma list such as `Commerce,Arts`, `Any`, or `Not verified`.
   - `Minimum_12th_Percentage` / `Minimum_10th_Percentage`: a number (0–100), `Not applicable` if the official
     criteria do not use that mark, or `Not verified`.
   - `Annual_Fees`: **per-year** amount in rupees as a plain number (`12000`). If the source gives a total course
     fee, divide it only if the source states the yearly fee; otherwise leave `Not verified`.
   - `Source_URL`: the exact official page/PDF. `Last_Verified`: the date you checked it (`2026-12-05`).
3. Run `python validate_dataset.py` — it flags bad numbers, missing sources and duplicates.
4. Run `python -m pytest` to be sure everything still works.

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `engine.py` | Validation, eligibility, budget filter, TF-IDF, ranking (no Streamlit code) |
| `dataset.csv` | Indian course–college records (see status above) |
| `validate_dataset.py` | Checks `dataset.csv` formatting |
| `tests/test_engine.py` | 32 automated tests (uses fake fixture colleges, only inside tests) |
| `requirements.txt`, `requirements-dev.txt` | App and test dependencies |
| `legacy/` | Original v1 `app.py` and synthetic dataset, kept for reference only |

## Recommendation workflow
1. **Validate** inputs (0–100 marks, Interest and Skills filled in, budget > ₹0; default budget ₹40,000/year).
2. **Eligibility:** stream, 12th % and 10th % are checked per course. A mark is only applied if that course's
   row has a number for it; `Not applicable` skips it; `Not verified` means the course cannot be confirmed.
3. **Yearly budget:** `Annual_Fees ≤ yearly budget`. Unverified fees are never treated as affordable.
4. **TF-IDF + cosine similarity** between (stream + interest + skills) and each remaining course's name, stream,
   description and careers.
5. **Rank** by similarity (ties: lower fee first) and show up to 5. Fewer qualify → fewer are shown.

The score is a **similarity score** (shared wording), not model accuracy, admission chance or job guarantee.
Courses that are not proven ineligible but have unverified details appear in a separate, clearly labelled
"could not confirm" section and are never presented as recommendations.

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
streamlit run app.py
```

## Testing
```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q               # engine tests: Science/Commerce/Arts, marks below requirement,
                                  # low budget, invalid %, empty interest/skills, nothing in budget, etc.
python validate_dataset.py        # dataset format check
```
Manual UI check: run the app, submit with Interest blank (expect an error), then with valid input.

## Deploy: GitHub + Streamlit Community Cloud
Deployment has **not** been performed for you; follow these steps with your own accounts.
1. Create a GitHub repository (e.g. `course-compass`), public.
2. Upload: `app.py`, `engine.py`, `dataset.csv`, `requirements.txt`, `README.md`, `validate_dataset.py`, the
   `tests/` and `legacy/` folders and `conftest.py` (GitHub: *Add file → Upload files*; drag folders in).
   `app.py`, `engine.py`, `dataset.csv` and `requirements.txt` must be in the repository root.
3. Commit changes.
4. Go to https://share.streamlit.io, sign in with GitHub, choose **Create app**, select your repository,
   branch `main`, main file `app.py`, then **Deploy**.
5. Later edits to `dataset.csv` committed on GitHub redeploy automatically.

## Troubleshooting
- `ModuleNotFoundError: engine` — `engine.py` must sit next to `app.py`.
- "Could not load dataset.csv" — keep the 14 column headers exactly as in the file.
- App recommends nothing — expected while fees/eligibility are "Not verified"; fill in verified rows.
