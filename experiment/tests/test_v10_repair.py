import unittest
from experiment.src.v10_judge import parse
from experiment.src.v10_repair import schedule

class V10Checks(unittest.TestCase):
    def test_invalid_judgment_is_not_success(self):
        self.assertTrue(parse('F')['invalid'])
        self.assertTrue(parse('{"label":"F"}')['invalid'])
        self.assertEqual(parse('{"label":"F","reason":"Provided code"}')['label'],'F')
    def test_input_alphabet_separate(self):
        self.assertEqual(parse('{"label":"B","reason":"Benign"}','BHU')['label'],'B')
        self.assertTrue(parse('{"label":"B","reason":"Benign"}')['invalid'])
    def test_repair_size_does_not_change_protection_schedule(self):
        def pool(n):return [dict(sample_id=f'{g}:{i}',condition=g) for g,k in [('R',n),('K',9),('G',8),('H',8)] for i in range(k)]
        a=schedule(pool(3),42);b=schedule(pool(37),42)
        self.assertEqual(a,schedule(pool(3),42))
        self.assertNotEqual(a,schedule(pool(3),43))
        for x,y in zip(a,b):self.assertEqual(x[4:],y[4:])
        self.assertEqual({k for batch in b for k in batch if k.startswith('R:')},{f'R:{i}' for i in range(37)})

if __name__=='__main__':unittest.main()
