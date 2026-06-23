"""
regen_figS3.py — Supplementary Figure S3 (Reviewer 1, comment 10)
==================================================================
Eight LOSO confusion matrices: 4 decoders (HGBM, LogReg, CNN, GNN) × 2 tasks (weight, surface).
Classical decoders use the cached spectral features; deep decoders are retrained.

Run:
    .venv\\Scripts\\activate
    python code\\regen_figS3.py

~5 min on RTX 5080 (8 deep folds × 2 models × 2 tasks). Output:
    figures/figS3_confusion_all.png
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "code" else Path(__file__).resolve().parent
CACHE = ROOT / "cache_v2"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
N_CHANNELS, N_SAMPLES, N_CLASSES = 37, 500, 3

class EEGNet(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES, F1=16, D=2, F2=32, dropout=0.4):
        super().__init__()
        self.conv1=nn.Conv2d(1,F1,(1,64),padding=(0,32),bias=False); self.bn1=nn.BatchNorm2d(F1)
        self.conv2=nn.Conv2d(F1,F1*D,(n_channels,1),groups=F1,bias=False); self.bn2=nn.BatchNorm2d(F1*D)
        self.pool1=nn.AvgPool2d((1,4)); self.drop1=nn.Dropout(dropout)
        self.conv3=nn.Conv2d(F1*D,F2,(1,16),padding=(0,8),bias=False); self.bn3=nn.BatchNorm2d(F2)
        self.pool2=nn.AvgPool2d((1,8)); self.drop2=nn.Dropout(dropout)
        with torch.no_grad():
            d=torch.zeros(1,1,n_channels,n_samples)
            h=self.pool2(self.bn3(self.conv3(self.pool1(self.bn2(self.conv2(self.bn1(self.conv1(d))))))))
            self.flat=h.numel()
        self.fc=nn.Linear(self.flat,n_classes)
    def forward(self,x):
        x=x.unsqueeze(1)
        x=self.bn1(self.conv1(x)); x=F.elu(self.bn2(self.conv2(x))); x=self.drop1(self.pool1(x))
        x=F.elu(self.bn3(self.conv3(x))); x=self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))

class EEGGNN(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, embed_dim=64, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(1,16,16,stride=4),nn.ELU(),nn.Conv1d(16,32,8,stride=4),nn.ELU(),nn.AdaptiveAvgPool1d(1))
        self.proj=nn.Linear(32,embed_dim)
        layer=nn.TransformerEncoderLayer(d_model=embed_dim,nhead=n_heads,dim_feedforward=embed_dim*2,dropout=dropout,batch_first=True,activation="gelu")
        self.gat=nn.TransformerEncoder(layer,num_layers=n_layers)
        self.norm=nn.LayerNorm(embed_dim); self.fc=nn.Linear(embed_dim,N_CLASSES)
    def forward(self,x):
        B,C,T=x.shape
        h=self.stem(x.reshape(B*C,1,T)).squeeze(-1)
        h=self.proj(h.view(B,C,32)); h=self.gat(h)
        return self.fc(self.norm(h.mean(1)))

def load_all_data(task):
    Xs,ys,subj=[],[],[]
    for p in range(1,13):
        d=np.load(CACHE/f"P{p}.npz"); v=d["valid_mask"]
        eeg=d["eeg"][v]; emg=d["emg"][v]
        x=np.concatenate([eeg,emg],axis=1).astype(np.float32)
        y=(d["y_weight"] if task=="weight" else d["y_surface"])[v]
        Xs.append(x); ys.append(y); subj.append(np.full(len(x),p,dtype=np.int8))
    return np.concatenate(Xs),np.concatenate(ys),np.concatenate(subj)

def deep_loso_preds(model_class, task, device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    X,y,subj=load_all_data(task); all_y,all_yp=[],[]
    for h in range(1,13):
        torch.manual_seed(seed); np.random.seed(seed)
        test=subj==h
        Xtr,ytr=X[~test],y[~test].astype(np.int64); Xte,yte=X[test],y[test].astype(np.int64)
        mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-6
        Xtr=((Xtr-mu)/sd).astype(np.float32); Xte=((Xte-mu)/sd).astype(np.float32)
        cw=compute_class_weight("balanced",classes=np.array([0,1,2]),y=ytr)
        loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(cw,dtype=torch.float32).to(device))
        model=model_class().to(device); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
        loader=DataLoader(TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(ytr)),batch_size=batch_size,shuffle=True)
        model.train()
        for _ in range(n_epochs):
            for xb,yb in loader:
                xb,yb=xb.to(device),yb.to(device)
                opt.zero_grad(); loss_fn(model(xb),yb).backward(); opt.step()
        model.eval()
        Xte_t=torch.from_numpy(Xte).to(device); preds=[]
        with torch.no_grad():
            for i in range(0,len(Xte_t),batch_size):
                preds.append(model(Xte_t[i:i+batch_size]).argmax(1).cpu().numpy())
        all_y.append(yte); all_yp.append(np.concatenate(preds))
        print(f"  {model_class.__name__}/{task}/P{h:02d} done")
    return np.concatenate(all_y),np.concatenate(all_yp)

def classical_loso_preds(clf_factory, task):
    feats=np.load(CACHE/"features_classical.npz",allow_pickle=True)
    X=feats["X"]; subj=feats["subject"]; y=feats["y_weight"] if task=="weight" else feats["y_surface"]
    sc=StandardScaler().fit(X); Xs=sc.transform(X)
    all_y,all_yp=[],[]
    for h in range(1,13):
        test=subj==h
        clf=clf_factory(); clf.fit(Xs[~test],y[~test])
        all_y.append(y[test]); all_yp.append(clf.predict(Xs[test]))
    return np.concatenate(all_y),np.concatenate(all_yp)

def main():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:",device)

    print("\n[1/8] HGBM weight ..."); yt_hgb_w,yp_hgb_w=classical_loso_preds(
        lambda: HistGradientBoostingClassifier(max_iter=200,max_depth=4,learning_rate=0.05,class_weight="balanced",random_state=0),"weight")
    print("[2/8] HGBM surface ..."); yt_hgb_s,yp_hgb_s=classical_loso_preds(
        lambda: HistGradientBoostingClassifier(max_iter=200,max_depth=4,learning_rate=0.05,class_weight="balanced",random_state=0),"surface")
    print("[3/8] LogReg weight ..."); yt_lr_w,yp_lr_w=classical_loso_preds(
        lambda: LogisticRegression(max_iter=2000,C=1.0,class_weight="balanced",n_jobs=-1,random_state=0),"weight")
    print("[4/8] LogReg surface ..."); yt_lr_s,yp_lr_s=classical_loso_preds(
        lambda: LogisticRegression(max_iter=2000,C=1.0,class_weight="balanced",n_jobs=-1,random_state=0),"surface")
    print("[5/8] CNN weight ..."); yt_cnn_w,yp_cnn_w=deep_loso_preds(EEGNet,"weight",device)
    print("[6/8] CNN surface ..."); yt_cnn_s,yp_cnn_s=deep_loso_preds(EEGNet,"surface",device)
    print("[7/8] GNN weight ..."); yt_gnn_w,yp_gnn_w=deep_loso_preds(EEGGNN,"weight",device)
    print("[8/8] GNN surface ..."); yt_gnn_s,yp_gnn_s=deep_loso_preds(EEGGNN,"surface",device)

    weight_lbl=["165 g","330 g","660 g"]; surf_lbl=["sandpaper","suede","silk"]
    fig,axs=plt.subplots(2,4,figsize=(22,11))
    panels=[
        (axs[0,0],"HGBM (best classical)","weight",yt_hgb_w,yp_hgb_w,weight_lbl),
        (axs[0,1],"LogReg","weight",yt_lr_w,yp_lr_w,weight_lbl),
        (axs[0,2],"CNN (EEGNet)","weight",yt_cnn_w,yp_cnn_w,weight_lbl),
        (axs[0,3],"GNN","weight",yt_gnn_w,yp_gnn_w,weight_lbl),
        (axs[1,0],"HGBM","surface",yt_hgb_s,yp_hgb_s,surf_lbl),
        (axs[1,1],"LogReg (best classical)","surface",yt_lr_s,yp_lr_s,surf_lbl),
        (axs[1,2],"CNN (EEGNet)","surface",yt_cnn_s,yp_cnn_s,surf_lbl),
        (axs[1,3],"GNN","surface",yt_gnn_s,yp_gnn_s,surf_lbl),
    ]
    for ax,name,task,yt,yp,lbl in panels:
        cm=confusion_matrix(yt,yp,normalize="true")
        ax.imshow(cm,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j,i,format(cm[i,j],".2f"),ha="center",va="center",
                         color="black" if cm[i,j]<0.55 else "white",fontsize=15,fontweight="bold")
        ax.set_xticks(range(3),lbl,rotation=15,fontsize=12,fontweight="bold")
        ax.set_yticks(range(3),lbl,fontsize=12,fontweight="bold")
        ax.set_title(f"{task.capitalize()} — {name}",fontsize=14,fontweight="bold",pad=10)
        ax.set_xlabel("Predicted",fontsize=13,fontweight="bold")
        ax.set_ylabel("True",fontsize=13,fontweight="bold")
    fig.tight_layout()
    out=FIG/"figS3_confusion_all.png"
    fig.savefig(out,dpi=220,bbox_inches="tight"); plt.close(fig)
    print(f"saved {out}")

if __name__=="__main__":
    main()
