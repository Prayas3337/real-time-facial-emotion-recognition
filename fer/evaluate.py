"""Evaluate checkpoints once on the held-out test split and write reports."""
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from torch.utils.data import DataLoader
from config import CLASS_NAMES, REPORTS_DIR
from .data import load_fer_csv, FERDataset, split_indices
from .models import build_model

def evaluate_model(model, loader, device):
    model.eval(); ys=[]; preds=[]
    with torch.inference_mode():
        for x,y in loader:
            preds.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    return {"accuracy": accuracy_score(ys,preds), "precision_macro": precision_score(ys,preds,average="macro",zero_division=0),
            "recall_macro": recall_score(ys,preds,average="macro",zero_division=0),
            "f1_macro": f1_score(ys,preds,average="macro",zero_division=0),
            "per_class": classification_report(ys,preds,target_names=CLASS_NAMES,output_dict=True,zero_division=0),
            "confusion_matrix": confusion_matrix(ys,preds,labels=range(7)).tolist(), "y_true":ys,"y_pred":preds}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True,type=Path); p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--model',choices=['cnn','mobilenet'],required=True); p.add_argument('--device',default='cpu'); p.add_argument('--batch-size',type=int,default=64)
    args=p.parse_args(); frame=load_fer_csv(args.csv)
    # The split seed is read from training metadata to preserve the held-out partition.
    split_path=REPORTS_DIR/f"{args.model}_split.json"
    if not split_path.exists(): raise FileNotFoundError(f"Missing training split manifest: {split_path}")
    split=json.loads(split_path.read_text()); test=split['test']
    loader=DataLoader(FERDataset(frame,test),batch_size=args.batch_size,shuffle=False)
    ckpt=torch.load(args.checkpoint,map_location=args.device,weights_only=False)
    model=build_model(args.model,pretrained=False).to(args.device); model.load_state_dict(ckpt['state_dict'])
    result=evaluate_model(model,loader,args.device); REPORTS_DIR.mkdir(parents=True,exist_ok=True)
    (REPORTS_DIR/f'{args.model}_test_metrics.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ('y_true','y_pred')},indent=2))
    cm=result['confusion_matrix']; fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(cm,annot=True,fmt='d',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
    ax.set(xlabel='Predicted',ylabel='Actual',title=f"{args.model} held-out test confusion matrix"); fig.tight_layout(); fig.savefig(REPORTS_DIR/f'{args.model}_confusion_matrix.png'); plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ('y_true','y_pred')},indent=2))
if __name__=='__main__': main()

