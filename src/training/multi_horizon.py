"""Train a genuine multi-horizon temporal forecaster from unified sequence NPZ files."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (1, 2, 4, 10)
DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018", "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}

class MultiHorizonLSTM(nn.Module):
    def __init__(self, input_dim=24, hidden_dim=64):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.risk_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in HORIZONS])
        self.intensity_heads = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in HORIZONS])
    def forward(self, x):
        h, _ = self.encoder(x)
        z = h[:, -1]
        return torch.cat([head(z) for head in self.risk_heads], dim=1), torch.cat([head(z) for head in self.intensity_heads], dim=1)

def load_split(split):
    arrays = {k: [] for k in ["X"] + [f"y_attack_h{h}" for h in HORIZONS] + [f"y_intensity_h{h}" for h in HORIZONS]}
    for day in DAYS[split]:
        path = ROOT / "data/sequences_unified" / f"{day}_TrafficForML_CICFlowMeter.npz"
        if not path.is_file(): raise FileNotFoundError(f"Missing sequence dataset: {path}. Run the canonical M1 pipeline first and ensure it writes the unified sequence contract.")
        with np.load(path) as d:
            for k in arrays:
                if k not in d: raise KeyError(f"{path.name} missing required array {k}")
                arrays[k].append(np.asarray(d[k]))
    return {k: np.concatenate(v, axis=0) for k,v in arrays.items()}

def choose_threshold(y, p, max_fpr=0.05):
    best = None
    for threshold in np.unique(np.r_[0.0, p, 1.0]):
        pred = (p >= threshold).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        fpr = fp / max(1, tn + fp)
        if fpr <= max_fpr:
            candidate = (recall_score(y, pred, zero_division=0), f1_score(y, pred, zero_division=0), float(threshold), float(fpr))
            if best is None or candidate[:2] > best[:2]: best = candidate
    return best[2:] if best else (1.0, 0.0)

def metrics(y, p, threshold):
    pred=(p>=threshold).astype(np.int8); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"threshold":float(threshold),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"fpr":float(fp/max(1,fp+tn)),"roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,"pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))>1 else None,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch-size',type=int,default=256); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr,va,te=(load_split(s) for s in ('train','val','test'))
    mean=tr['X'].reshape(-1,tr['X'].shape[-1]).mean(0); std=tr['X'].reshape(-1,tr['X'].shape[-1]).std(0); std[std<1e-6]=1.0
    def tensor(d): return torch.tensor(np.nan_to_num((d['X']-mean)/std),dtype=torch.float32)
    xt,xv,xe=map(tensor,(tr,va,te)); device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    ys=lambda d: np.column_stack([d[f'y_attack_h{h}'] for h in HORIZONS]).astype(np.float32)
    rs=lambda d: np.column_stack([d[f'y_intensity_h{h}'] for h in HORIZONS]).astype(np.float32)
    ytr,yv,yte=map(ys,(tr,va,te)); rtr,rv,rte=map(rs,(tr,va,te))
    pos=np.clip((1-ytr.mean(0))/np.maximum(ytr.mean(0),1e-4),1,100)
    train=DataLoader(TensorDataset(xt,torch.tensor(ytr),torch.tensor(rtr)),batch_size=args.batch_size,shuffle=True)
    val=DataLoader(TensorDataset(xv,torch.tensor(yv),torch.tensor(rv)),batch_size=args.batch_size)
    model=MultiHorizonLSTM(xt.shape[-1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    best=float('inf'); best_state=None
    pw=torch.tensor(pos,dtype=torch.float32,device=device)
    for epoch in range(args.epochs):
        model.train()
        for x,y,r in train:
            x,y,r=x.to(device),y.to(device),r.to(device); opt.zero_grad(); logits,intensity=model(x)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=pw)+2*nn.functional.l1_loss(intensity,r)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        model.eval(); losses=[]
        with torch.no_grad():
            for x,y,r in val:
                logits,intensity=model(x.to(device)); losses.append((nn.functional.binary_cross_entropy_with_logits(logits,y.to(device),pos_weight=pw)+2*nn.functional.l1_loss(intensity,r.to(device))).item())
        score=float(np.mean(losses))
        if score<best: best=score; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f"epoch={epoch+1} val_loss={score:.6f} best={best:.6f}")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv,rvp=model(xv.to(device)); pt,rpt=model(xe.to(device)); pv=torch.sigmoid(pv).cpu().numpy(); pt=torch.sigmoid(pt).cpu().numpy(); rvp=rvp.cpu().numpy(); rpt=rpt.cpu().numpy()
    thresholds={}; report={}
    for i,h in enumerate(HORIZONS):
        threshold,fpr=choose_threshold(yv[:,i],pv[:,i]); thresholds[str(h)]=threshold
        report[f'{h}_steps']={"validation_threshold_fpr":fpr,"test":metrics(yte[:,i],pt[:,i],threshold),"intensity_mae":float(np.mean(np.abs(rte[:,i]-rpt[:,i])))}
    out=ROOT/'models'/'multi_horizon'; out.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":best_state,"input_dim":int(xt.shape[-1]),"hidden_dim":64,"sequence_length":int(xt.shape[1]),"horizons":list(HORIZONS),"feature_mean":mean.tolist(),"feature_std":std.tolist(),"thresholds":thresholds,"seed":args.seed},out/'model.pt')
    (ROOT/'reports').mkdir(exist_ok=True); (ROOT/'reports'/'m2_multi_horizon_metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print(f"Saved model: {out/'model.pt'}")
if __name__=='__main__': main()
