import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import yaml
from src.pipeline.m2_inference import FEATURES, ForecastEngine, MultiHorizonLSTM
from src.pipeline.data_pipeline import load_config

class TestM2Engine(unittest.TestCase):
    def test_inference_feature_order_matches_canonical_pipeline(self):
        config = load_config()
        self.assertEqual(FEATURES, config["features"]["names"])

    def test_checkpoint_loads_and_returns_real_four_horizon_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pt'; model=MultiHorizonLSTM()
            torch.save({'state_dict':model.state_dict(),'input_dim':24,'hidden_dim':64,'sequence_length':10,'horizons':[1,2,4,10],'feature_mean':[0.0]*24,'feature_std':[1.0]*24,'thresholds':{'1':0.3,'2':0.4,'4':0.5,'10':0.6}},path)
            engine=ForecastEngine(path,device='cpu'); result=engine.predict(np.ones((10,24),dtype=np.float32))
            self.assertEqual(set(result['forecast_horizons']),{'30s_ahead','60s_ahead','120s_ahead','300s_ahead'})
            self.assertEqual(len(result['attributions_by_horizon']),4)
            self.assertIn('threshold',result['early_warning'])
            self.assertEqual(result['mitre_attack']['tactic'],'Unassigned')
    def test_invalid_input_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pt'; model=MultiHorizonLSTM()
            torch.save({'state_dict':model.state_dict(),'input_dim':24,'hidden_dim':64,'sequence_length':10,'horizons':[1,2,4,10],'feature_mean':[0.0]*24,'feature_std':[1.0]*24,'thresholds':{'1':.3,'2':.3,'4':.3,'10':.3}},path)
            engine=ForecastEngine(path,device='cpu')
            with self.assertRaises(ValueError): engine.predict(np.zeros((9,24),dtype=np.float32))

if __name__=='__main__': unittest.main()
