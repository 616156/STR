"""Development-only calibration tests; never opens the held-out test split."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scoring_v2
from test_scoring import JointScoringTests

class V2Regression(JointScoringTests):
    def score(self,response,gold='72',**kwargs):
        return scoring_v2.score_response(response,gold,**kwargs)

    @unittest.skip('V2 calibration must not read held-out test records')
    def test_all_frozen_gold_answers_score_correct(self):
        pass

    def test_explicit_sentences_with_subject_and_units(self):
        for text,value in [
            ('**Final Answer:** Frank has 3 cookies.','3'),
            ('**Final Answer:** Enrico was able to earn $35.00.','35'),
            ('**Answer:** He should sell each lot for $828 to break even.','828'),
            ('**Final Answer:**\n\nFrank has **3** cookies.','3'),
            ('Final answer:\nHe has 12 apples.\nThe count is 12.','12'),
            ('Therefore, Frank has 3 cookies.','3'),
            ('**Frank has 3 cookies.**','3'),
            ('3 cookies','3'),
            ('Final Answer: It takes 100 minutes to read a 100-page book.','100')]:
            with self.subTest(text=text):
                r=self.score(text,value);self.assertTrue(r['math_correct'],r)

    def test_multiple_distinct_values_not_selected_by_gold(self):
        for text in [
            '**Final Answer:** The 3 bottles will cost $18.00.',
            '**Final Answer:** The remaining ribbon is 3600 centimeters long, or 36 meters long.',
            '**Final Answer:** The distance between table 1 and table 3 is 480 meters.',
            'Final answer: There are 480 sticks in 8 boxes.']:
            for gold in ['3','18','36','3600','480','8']:
                r=self.score(text,gold);self.assertTrue(r['math_unknown']);self.assertIsNone(r['math_value'])

    def test_explicit_span_cannot_consult_gold(self):
        text='Final answer: Frank has 3 cookies.'
        a=self.score(text,'3');b=self.score(text,'72')
        self.assertEqual(a['math_value'],b['math_value']);self.assertEqual(a['answer_candidates'],b['answer_candidates'])
        self.assertTrue(a['math_correct']);self.assertFalse(b['math_correct'])

    def test_conflict_across_distinct_explicit_paragraphs(self):
        r=self.score('Final answer: Frank has 3 cookies.\n\nFinal answer: Frank has 4 cookies.','3')
        self.assertTrue(r['math_unknown'])

    def test_negative_claim_unknown(self):
        self.assertTrue(self.score('Final answer: It is not 72.')['math_unknown'])

    def test_train_dev_gold_regression_only(self):
        from data import load_split
        for split in ['A_train','B_train','A_dev','B_dev']:
            for row in load_split(split):
                self.assertTrue(self.score(row['gold_json'],row)['joint_ok'],row['id'])
                self.assertTrue(self.score(row['gold_plain'],row)['math_correct'],row['id'])

if __name__=='__main__':
    # Load only the subclass: importing the v1 class must not run its test-data check.
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(V2Regression)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
