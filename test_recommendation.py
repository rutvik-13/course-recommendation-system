
from recommendation import load_dataset, recommend_courses
df=load_dataset()
assert len(df)>=600, len(df)
assert df.Course_ID.nunique()==len(df)
profile={"tenth":80,"twelfth":75,"stream":"Commerce","skills":["Accounting","Excel"],"interests":["Finance","Business"],"min_budget":0,"max_budget":300000,"fee_preference":"Total","study_mode":"Any"}
out=recommend_courses(df,profile,5)
assert len(out)<=5
assert out.Course_Name.nunique()==len(out), "Duplicate course names found in recommendations"
assert (out.Minimum_12th_Percentage<=75).all()
assert (out.Minimum_10th_Percentage<=80).all()
print(f"PASS: {len(df)} rows, {df.Course_ID.nunique()} unique IDs, {len(out)} eligible recommendations.")
