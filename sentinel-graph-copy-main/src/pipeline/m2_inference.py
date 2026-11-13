"""Inference for the trained four-horizon LSTM forecaster."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
FEATURES=["total_packets_mean","total_packets_sum","total_packets_max","total_bytes_mean","total_bytes_sum","total_bytes_max","avg_packet_size_mean","avg_packet_size_max","fwd_ratio_mean","fwd_ratio_max","bwd_ratio_mean","bwd_ratio_max","byte_rate_mean","byte_rate_max","packet_rate_mean","packet_rate_max","syn_rate_mean","syn_rate_max","ack_rate_mean","ack_rate_max","rst_rate_mean","rst_rate_max","flow_duration_mean","flow_duration_max"]
HORIZONS=(1,2,4,10)
class MultiHorizonLSTM(nn.Module):
    def __init__(self,input_dim=24,hidden_dim=64):
        super().__init__(); self.encoder=nn.LSTM(input_dim,hidden_dim,num_layers=2,batch_first=True,dropout=.2)
        self.risk_heads=nn.ModuleList([nn.Linear(hidden_dim,1) for _ in HORIZONS]); self.intensity_heads=nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim,1),nn.Sigmoid()) for _ in HORIZONS])
    def forward(self,x):
        out,_=self.encoder(x); z=out[:,-1]; return torch.cat([h(z) for h in self.risk_heads],1),torch.cat([h(z) for h in self.intensity_heads],1)
class ForecastEngine:
    def __init__(self, model_path=None, device=None):
        self.path=Path(model_path) if model_path else ROOT/'models/multi_horizon/model.pt'
        if not self.path.exists(): raise FileNotFoundError(f"Multi-horizon model not found: {self.path}. Run python -m src.training.multi_horizon first.")
        self.device=device or ('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        ckpt=torch.load(self.path,map_location=self.device,weights_only=False)
        if ckpt.get('horizons')!=list(HORIZONS) or ckpt.get('input_dim')!=24: raise ValueError('Incompatible checkpoint contract')
        self.mean=np.asarray(ckpt['feature_mean'],np.float32); self.std=np.asarray(ckpt['feature_std'],np.float32); self.thresholds={int(k):float(v) for k,v in ckpt['thresholds'].items()}
        self.model=MultiHorizonLSTM(24,int(ckpt['hidden_dim'])).to(self.device); self.model.load_state_dict(ckpt['state_dict']); self.model.eval()
    def predict(self,sequence):
        x=np.asarray(sequence,dtype=np.float32)
        if x.shape!=(10,24): raise ValueError(f'Expected (10,24), got {x.shape}')
        if not np.isfinite(x).all(): raise ValueError('Sequence contains NaN or infinite values')
        z=torch.tensor(((x-self.mean)/self.std)[None],dtype=torch.float32,device=self.device,requires_grad=True)
        logits,intensity=self.model(z); probs=torch.sigmoid(logits)[0].detach().cpu().numpy(); intens=intensity[0].detach().cpu().numpy()
        attrs=[]
        # Integrated-gradient approximation with a zero-normalized baseline.
        for i,h in enumerate(HORIZONS):
            self.model.zero_grad(set_to_none=True); score=logits[0,i]; grad=torch.autograd.grad(score,z,retain_graph=i<len(HORIZONS)-1)[0]
            contrib=(grad*z).detach().abs().mean(dim=1)[0].cpu().numpy(); ids=np.argsort(contrib)[::-1][:5]
            attrs.append({"horizon_seconds":h*30,"features":[{"feature":FEATURES[j],"attribution":float(contrib[j]),"delta":float(contrib[j]),"current_value":float(x[-1,j])} for j in ids]})
        horizons={f'{h*30}s_ahead':float(probs[i]) for i,h in enumerate(HORIZONS)}
        threshold=self.thresholds[1]; risk=float(probs[0]); alert='CRITICAL' if risk>=max(.85,threshold) else 'ELEVATED' if risk>=max(.5,threshold) else 'WATCH' if risk>=threshold else 'NORMAL'
        return {"forecast_horizons":horizons,"thresholds_by_horizon":{f'{h*30}s_ahead':float(self.thresholds[h]) for h in HORIZONS},"predicted_intensity":float(intens[0]),"intensity_by_horizon":{f'{h*30}s_ahead':float(intens[i]) for i,h in enumerate(HORIZONS)},"early_warning":{"status":alert,"threshold":threshold,"validation_fpr_target":0.05},"mitre_attack":{"tactic":"Unassigned","technique_id":"N/A","description":"Attack-stage prediction is not enabled: flow labels do not establish a ground-truth MITRE tactic."},"top_attributions":attrs[0]['features'],"attributions_by_horizon":attrs,"current_state_summary":{"total_packets":float(x[-1,1]),"total_bytes":float(x[-1,4]),"packet_rate":float(x[-1,14])}}
