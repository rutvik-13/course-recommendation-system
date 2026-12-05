import ast, unittest
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
with open("app.py",encoding="utf-8") as f:
    tree=ast.parse(f.read())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="recommend_courses")
ns={"pd":pd,"np":np,"TfidfVectorizer":TfidfVectorizer,"cosine_similarity":cosine_similarity}
exec(compile(ast.Module(body=[node],type_ignores=[]),"app.py","exec"),ns)
recommend=ns["recommend_courses"]
def data():
    return pd.DataFrame([
      dict(student_stream="Science",minimum_12th_percentage=50,minimum_10th_percentage=np.nan,recommended_interests="technology programming",recommended_skills="python",course_name="BCA",institution="Test",learning_mode="Regular",eligibility="10+2 pass",fees_inr_per_year=30000,career_opportunities="IT developer",category="Computing",course_description="Computer applications"),
      dict(student_stream="Commerce",minimum_12th_percentage=45,minimum_10th_percentage=60,recommended_interests="business accounting",recommended_skills="excel",course_name="BCom",institution="Test",learning_mode="ODL",eligibility="10+2 and 60% in 10th",fees_inr_per_year=5000,career_opportunities="accounts",category="Commerce",course_description="Commerce accounting"),
      dict(student_stream="Arts",minimum_12th_percentage=40,minimum_10th_percentage=np.nan,recommended_interests="history writing",recommended_skills="research",course_name="BA History",institution="Test",learning_mode="ODL",eligibility="10+2 pass",fees_inr_per_year=5500,career_opportunities="research",category="Arts",course_description="History and society")
    ])
class Tests(unittest.TestCase):
    def test_existing_similarity(self):
        self.assertEqual(recommend(data(),"Science",70,"technology","python",70,40000).iloc[0].course_name,"BCA")
    def test_tenth_cutoff(self):
        self.assertTrue(recommend(data(),"Commerce",70,"business","accounting",55,40000).empty)
        self.assertEqual(recommend(data(),"Commerce",70,"business","accounting",65,40000).iloc[0].course_name,"BCom")
    def test_twelfth_cutoff(self):
        result=recommend(data(),"Science",40,"technology","python",70,40000)
        self.assertFalse(result.empty)
        self.assertTrue(result.iloc[0]["eligibility_note"].startswith("Below listed 12th minimum"))
    def test_annual_budget(self):
        self.assertTrue(recommend(data(),"Science",70,"technology","python",70,20000).empty)
        self.assertEqual(int(recommend(data(),"Science",70,"technology","python",70,40000).iloc[0].fees_inr_per_year),30000)
    def test_three_streams(self):
        for s,i,k in [("Science","technology","python"),("Commerce","business","accounting"),("Arts","history","research")]:
            self.assertFalse(recommend(data(),s,70,i,k,70,40000).empty)
    def test_no_budget_match(self):
        self.assertTrue(recommend(data(),"Arts",70,"history","research",70,100).empty)
if __name__=="__main__": unittest.main(verbosity=2)
