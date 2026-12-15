"""Inference for the trained four-horizon LSTM forecaster."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.pipeline.mitre import FAMILIES, MITRE_MAP

ROOT=Path(__file__).resolve().parents[2]
FEATURES=["total_packets_mean","total_packets_sum","total_packets_max","total_bytes_mean","total_bytes_sum","total_bytes_max","avg_packet_size_mean","avg_packet_size_max","fwd_ratio_mean","fwd_ratio_max","bwd_ratio_mean","bwd_ratio_max","byte_rate_mean","byte_rate_max","packet_rate_mean","packet_rate_max","syn_rate_mean","syn_rate_max","ack_rate_mean","ack_rate_max","rst_rate_mean","rst_rate_max","flow_duration_mean","flow_duration_max"]
HORIZONS=(1,2,4,10)
class MultiHorizonLSTM(nn.Module):
    def __init__(self,input_dim=24,hidden_dim=64):
        super().__init__(); self.encoder=nn.LSTM(input_dim,hidden_dim,num_layers=2,batch_first=True,dropout=.2)
        self.risk_heads=nn.ModuleList([nn.Linear(hidden_dim,1) for _ in HORIZONS]); self.intensity_heads=nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim,1),nn.Sigmoid()) for _ in HORIZONS])
    def forward(self,x):
        out,_=self.encoder(x); z=out[:,-1]; return torch.cat([h(z) for h in self.risk_heads],1),torch.cat([h(z) for h in self.intensity_heads],1)
class FamilyLSTM(nn.Module):
    def __init__(self,input_dim=24,hidden_dim=64,n_classes=len(FAMILIES)):
        super().__init__(); self.encoder=nn.LSTM(input_dim,hidden_dim,num_layers=2,batch_first=True,dropout=.2); self.head=nn.Linear(hidden_dim,n_classes)
    def forward(self,x):
        out,_=self.encoder(x); return self.head(out[:,-1])
class ForecastEngine:
    def __init__(self, model_path=None, device=None):
        self.path=Path(model_path) if model_path else ROOT/'models/multi_horizon/model.pt'
        if not self.path.exists(): raise FileNotFoundError(f"Multi-horizon model not found: {self.path}. Run python -m src.training.multi_horizon first.")
        self.device=device or ('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
        ckpt=torch.load(self.path,map_location=self.device,weights_only=True)
        if ckpt.get('horizons')!=list(HORIZONS) or ckpt.get('input_dim')!=24: raise ValueError('Incompatible checkpoint contract')
        self.mean=np.asarray(ckpt['feature_mean'],np.float32); self.std=np.asarray(ckpt['feature_std'],np.float32); self.thresholds={int(k):float(v) for k,v in ckpt['thresholds'].items()}
        self.model=MultiHorizonLSTM(24,int(ckpt['hidden_dim'])).to(self.device); self.model.load_state_dict(ckpt['state_dict']); self.model.eval()
        self.family_model=None; self.family_mean=self.family_std=None; self.family_threshold=0.95
        fam_path=ROOT/'models/family/model.pt'
        if fam_path.exists():
            fck=torch.load(fam_path,map_location=self.device,weights_only=True)
            self.family_model=FamilyLSTM(24,int(fck['hidden_dim'])).to(self.device)
            self.family_model.load_state_dict(fck['state_dict']); self.family_model.eval()
            self.family_mean=np.asarray(fck['feature_mean'],np.float32); self.family_std=np.asarray(fck['feature_std'],np.float32)
            self.family_threshold=float(fck.get('abstention_threshold',0.95))
    def _mitre_evidence(self,x,top_features):
        # R2 finding (ADR-0014): family classifier recognises train families
        # but test families are unseen under chronological split (per-family
        # precision 0), so technique assignment stays disabled; we surface
        # the candidate + confidence + evidence and abstain.
        base={"tactic":"Unassigned","technique_id":"N/A","status":"abstained",
              "family_candidate":None,"confidence":None,"evidence":[],
              "description":"MITRE assignment abstained: family classifier has no proven precision on unseen attack families (ADR-0014)."}
        if self.family_model is None:
            base["description"]="Family classifier not loaded; MITRE assignment abstained."
            return base
        z=torch.tensor(np.nan_to_num((x-self.family_mean)/self.family_std)[None],dtype=torch.float32,device=self.device)
        with torch.no_grad():
            probs=torch.softmax(self.family_model(z),dim=1)[0].cpu().numpy()
        idx=int(probs.argmax()); fam=FAMILIES[idx]; conf=float(probs[idx])
        base["family_candidate"]=fam; base["confidence"]=conf
        base["evidence"]=[f["feature"] for f in top_features[:3]]
        if fam in MITRE_MAP:
            base["candidate_mapping"]=MITRE_MAP[fam]
        if fam=="benign":
            base["description"]=f"Family classifier leans benign ({conf:.2f}); no technique assigned."
        elif conf<self.family_threshold:
            base["description"]=f"Family candidate {fam} below abstention threshold {self.family_threshold:.2f} (confidence {conf:.2f}); no technique assigned."
        else:
            base["description"]=f"Family candidate {fam} at {conf:.2f}, but assignment disabled until per-family precision is proven on unseen families (ADR-0014)."
        return base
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
        mitre=self._mitre_evidence(x,attrs[0]['features'])
        return {"forecast_horizons":horizons,"thresholds_by_horizon":{f'{h*30}s_ahead':float(self.thresholds[h]) for h in HORIZONS},"predicted_intensity":float(intens[0]),"intensity_by_horizon":{f'{h*30}s_ahead':float(intens[i]) for i,h in enumerate(HORIZONS)},"early_warning":{"status":alert,"threshold":threshold,"validation_fpr_target":0.05},"mitre_attack":mitre,"top_attributions":attrs[0]['features'],"attributions_by_horizon":attrs,"current_state_summary":{"total_packets":float(x[-1,1]),"total_bytes":float(x[-1,4]),"packet_rate":float(x[-1,14])}}
