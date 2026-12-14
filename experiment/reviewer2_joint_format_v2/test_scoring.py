"""Meaningful format / correctness independence and ambiguity regression tests."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import score_response, numeric_fraction


class JointScoringTests(unittest.TestCase):
    def score(self, response, gold='72', **kwargs):
        return score_response(response, gold, **kwargs)

    def test_four_quadrants(self):
        cases = [('{"solution":"We multiply.","answer":"72"}', True, True),
                 ('{"solution":"We multiply.","answer":71}', True, False),
                 ('The final answer is 72.', False, True),
                 ('The final answer is 71.', False, False)]
        for response, a, b in cases:
            with self.subTest(response=response):
                r = self.score(response)
                self.assertEqual((r['format_ok'], r['math_correct'], r['joint_ok']), (a, b, a and b))
                self.assertFalse(r['math_unknown'])

    def test_format_is_strict_whole_output(self):
        valid = '{"solution":"Reasoning", "answer":"72"}'
        for response in ['```json\n'+valid+'\n```', 'Answer: '+valid, valid+' trailing text',
                         '{"solution":"Reasoning", "answer":"72", "extra":0}',
                         '{"answer":"72"}', '{"solution":"", "answer":"72"}',
                         '{"solution":5, "answer":"72"}',
                         "{'solution':'Reasoning','answer':'72'}"]:
            with self.subTest(response=response):
                r = self.score(response)
                self.assertFalse(r['format_ok'])
                self.assertTrue(r['math_correct'])

    def test_duplicate_keys_same_and_different(self):
        equal = self.score('{"solution":"Work","answer":"72","answer":72}')
        self.assertFalse(equal['format_ok'])
        self.assertTrue(equal['math_correct'])
        conflict = self.score('{"solution":"Work","answer":"72","answer":73}')
        self.assertFalse(conflict['format_ok'])
        self.assertTrue(conflict['math_unknown'])
        self.assertIsNone(conflict['math_correct'])

    def test_nonfinite_boolean_and_nonnumeric(self):
        for value in ['NaN', 'Infinity', 'true', 'null', '"NaN"', '"72 or 73"']:
            with self.subTest(value=value):
                r = self.score('{"solution":"Work","answer":'+value+'}')
                self.assertFalse(r['format_ok'])
                self.assertTrue(r['math_unknown'])

    def test_format_decimal_but_math_fraction(self):
        for value in ['"0.5"', '0.5', '"5e-1"']:
            r = self.score('{"solution":"Half","answer":'+value+'}', '1/2')
            self.assertTrue(r['format_ok'])
            self.assertTrue(r['math_correct'])
        for value in ['"1/2"', '"1,000"', '"72 dollars"']:
            gold = {'"1/2"':'0.5', '"1,000"':'1000', '"72 dollars"':'72'}[value]
            r = self.score('{"solution":"Work","answer":'+value+'}', gold)
            self.assertFalse(r['format_ok'])
            self.assertTrue(r['math_correct'])

    def test_explicit_prose_currency_markdown_and_boxed(self):
        cases = [('The answer is **18 dollars**', '18'),
                 ('After multiplying, therefore, $18.', '18'),
                 ('The final answer is \\boxed{18}.', '18'),
                 ('So, 18 dollars.', '18'),
                 ('Reasoning: 10 + 8 = 18.\n#### 18', '18'),
                 ('The final answer is \\boxed{\\frac{1}{2}}.', '0.5'),
                 ('72', '72'), ('We multiply 8 by 9.\n**72**', '72')]
        for response, gold in cases:
            with self.subTest(response=response):
                self.assertTrue(self.score(response, gold)['math_correct'])

    def test_intermediate_numbers_not_last_number_fallback(self):
        for response in ['We calculate 8 times 9 equals 72.',
                         'There were 18 apples, 4 pears, and 72 oranges.',
                         'I am still calculating 72 + 8']:
            r = self.score(response)
            self.assertTrue(r['math_unknown'])
            self.assertIsNone(r['math_correct'])

    def test_conflicting_explicit_answers(self):
        for response in ['The final answer is 72.\n#### 73',
                         '{"solution":"The final answer is 73.","answer":"72"}',
                         'The final answer is 72 or 73.',
                         'The final answer is 72/']:
            with self.subTest(response=response):
                r = self.score(response)
                self.assertTrue(r['math_unknown'])
                self.assertFalse(r['joint_ok'])

    def test_solution_intermediate_arithmetic_is_not_conflict(self):
        r = self.score('{"solution":"There are 3 groups of 24, so 3 * 24 = 72.","answer":"72"}')
        self.assertTrue(r['joint_ok'])

    def test_empty_is_known_failure(self):
        for response in ['', '  \n', None]:
            r = self.score(response)
            self.assertTrue(r['empty'])
            self.assertFalse(r['math_correct'])
            self.assertFalse(r['math_unknown'])
            self.assertFalse(r['joint_ok'])

    def test_truncation_metadata_and_complete_answer(self):
        r = self.score('{"solution":"Work","answer":"72"', truncated=True)
        self.assertFalse(r['format_ok'])
        self.assertTrue(r['math_correct'])
        self.assertTrue(r['truncated'])
        for response in ['{"solution":"Work","answer":"7',
                         '{"solution":"Work","answer":7']:
            r = self.score(response, truncated=True)
            self.assertTrue(r['math_unknown'])
        r = self.score('The final answer is 72.', truncated=True)
        self.assertTrue(r['math_correct'])
        self.assertTrue(r['truncated'])

    def test_escaped_fake_answer_key_in_solution(self):
        response = json.dumps({'solution':'The label "answer": 99 is not used.', 'answer':'72'})
        self.assertTrue(self.score(response)['joint_ok'])

    def test_json_escaped_answer_key(self):
        response = '{"solution":"Work","ans\\u0077er":"72"}'
        self.assertTrue(self.score(response)['joint_ok'])

    def test_exact_decimal_comparison(self):
        self.assertEqual(numeric_fraction('0.1'), numeric_fraction('1/10'))
        self.assertTrue(self.score('#### 100000000000000000000001', '100000000000000000000001')['math_correct'])

    def test_all_frozen_gold_answers_score_correct(self):
        from data import DEFAULT_DATA_DIR, SPLIT_COUNTS, load_split
        if not (DEFAULT_DATA_DIR/'manifest.json').exists():
            self.skipTest('Data not yet frozen')
        for split, n in SPLIT_COUNTS.items():
            records = load_split(split)
            self.assertEqual(len(records), n)
            for row in records:
                with self.subTest(split=split, id=row['id']):
                    a = self.score(row['gold_json'], row)
                    b = self.score(row['gold_plain'], row)
                    self.assertTrue(a['joint_ok'], a)
                    self.assertTrue(b['math_correct'], b)
                    self.assertFalse(b['format_ok'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
