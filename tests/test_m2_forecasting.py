import unittest
import numpy as np
from src.training.multi_horizon import choose_threshold, metrics

class TestM2Forecasting(unittest.TestCase):
    def test_threshold_respects_validation_fpr_cap(self):
        y=np.array([0,0,0,0,1,1],dtype=np.int8)
        p=np.array([.1,.2,.3,.4,.8,.9])
        threshold,fpr=choose_threshold(y,p,max_fpr=.05)
        self.assertLessEqual(fpr,.05)
        self.assertEqual(threshold,.8)
    def test_metrics_include_fpr_and_confusion_counts(self):
        result=metrics(np.array([0,0,1,1]),np.array([.1,.8,.7,.2]),.5)
        self.assertEqual(result['fp'],1); self.assertEqual(result['fn'],1)
        self.assertEqual(result['fpr'],.5); self.assertEqual(result['f1'],.5)

if __name__=='__main__': unittest.main()
