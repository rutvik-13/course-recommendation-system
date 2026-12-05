"""Check dataset.csv before you commit it:  python validate_dataset.py"""
import sys
from pathlib import Path

from engine import STREAMS, dataset_report, is_not_applicable, is_unverified, load_dataset, to_number

df = load_dataset(Path(__file__).parent / "dataset.csv")
problems = []
for i, r in df.iterrows():
    line, tag = i + 2, f"{r['College_Name']} / {r['Course_Name']}"
    for col in ("Minimum_10th_Percentage", "Minimum_12th_Percentage"):
        n = to_number(r[col])
        if n is not None and not 0 <= n <= 100:
            problems.append(f"line {line}: {tag}: {col} must be 0-100")
        if n is None and not (is_unverified(r[col]) or is_not_applicable(r[col])):
            problems.append(f"line {line}: {tag}: {col} must be a number, 'Not applicable' or 'Not verified'")
    fee = to_number(r["Annual_Fees"])
    if fee is None and not is_unverified(r["Annual_Fees"]):
        problems.append(f"line {line}: {tag}: Annual_Fees must be a plain number or 'Not verified'")
    if fee is not None:
        if fee < 0:
            problems.append(f"line {line}: {tag}: Annual_Fees is negative")
        if not r["Source_URL"].lower().startswith("http"):
            problems.append(f"line {line}: {tag}: a verified fee needs a Source_URL")
        if is_unverified(r["Last_Verified"]):
            problems.append(f"line {line}: {tag}: a verified fee needs a Last_Verified date")
    if not is_unverified(r["Stream"]):
        for s in r["Stream"].replace(";", ",").replace("/", ",").split(","):
            if s.strip().lower() not in {x.lower() for x in STREAMS} | {"any", "all"}:
                problems.append(f"line {line}: {tag}: unknown stream '{s.strip()}'")
if df.duplicated(["College_Name", "Course_Name"]).any():
    problems.append("duplicate College_Name + Course_Name rows found")

print("Dataset report:", dataset_report(df))
print("\n".join(problems) if problems else "No format problems found.")
sys.exit(1 if problems else 0)
