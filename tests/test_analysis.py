import unittest
from analyze_rwf import analyze


class AnalysisTests(unittest.TestCase):
    def test_pairing_uses_identity_not_row_order(self):
        a={'x':{'label':0,'prediction':1,'probability':.8},'y':{'label':1,'prediction':1,'probability':.9}}
        b={'y':{'label':1,'prediction':0,'probability':.1},'x':{'label':0,'prediction':0,'probability':.2}}
        result,_,_=analyze(a,b)
        self.assertEqual(result['paired_table']['counts'],[[0,1],[1,0]])
        self.assertEqual(result['mcnemar']['pvalue'],1)

    def test_mismatched_labels_rejected(self):
        with self.assertRaises(ValueError):
            analyze({'x':{'label':0}}, {'x':{'label':1}})

    def test_no_discordance_returns_p_one(self):
        a={'x':{'label':0,'prediction':0,'probability':.1},'y':{'label':1,'prediction':1,'probability':.9}}
        result,_,_=analyze(a,a)
        self.assertEqual(result['mcnemar']['discordant_pairs'],0)
        self.assertEqual(result['mcnemar']['pvalue'],1)
