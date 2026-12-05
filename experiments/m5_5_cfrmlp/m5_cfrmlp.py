"""Paired feature ablation with the supplied, unchanged repository CFRMLP."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from m5_mlp import load
from models import CFRMLP

def main():
 p=argparse.ArgumentParser(); p.add_argument('--setup',required=True); p.add_argument('--benchmark',required=True); p.add_argument('--out',default='m5_cfrmlp_results'); args=p.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1); x,y,g,folds=load(args.setup,args.benchmark)
 labels=np.array(['wood','steel','glass','plastic'])[y]; enc=LabelEncoder().fit(labels); y=enc.transform(labels); order=enc.transform(['wood','steel','glass','plastic']); seeds=[42,559,560]; rows=[]; preds=[]; losses=[]
 for name,feat in [('magnitude',x),('log_magnitude',np.log10(np.maximum(x,1e-12)))]:
  feat=feat.astype(np.float32)
  for i,f in enumerate(folds,1):
   te=np.isin(g,f); tr=~te; assert tr.sum()==160 and te.sum()==40
   sc=StandardScaler().fit(feat[tr]); a=torch.from_numpy(sc.transform(feat[tr]).astype(np.float32)); b=torch.from_numpy(y[tr]).long(); c=torch.from_numpy(sc.transform(feat[te]).astype(np.float32))
   for s in seeds:
    np.random.seed(s); torch.manual_seed(s); model=CFRMLP(77,4); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); criterion=nn.CrossEntropyLoss()
    for epoch in range(60):
     model.train(); total=0.
     for ids in torch.randperm(len(a)).split(32):
      opt.zero_grad(); loss=criterion(model(a[ids]),b[ids]); loss.backward(); opt.step(); total+=loss.item()*len(ids)
     losses.append(dict(feature=name,fold=i,seed=s,epoch=epoch+1,loss=total/len(a)))
    model.eval()
    with torch.no_grad(): q=model(c).argmax(1).numpy()
    rows.append(dict(feature=name,fold=i,seed=s,accuracy=accuracy_score(y[te],q),macro_f1=f1_score(y[te],q,average='macro')))
    preds.extend(dict(feature=name,fold=i,seed=s,geometry_id=int(gg),actual=aa,predicted=bb) for gg,aa,bb in zip(g[te],labels[te],enc.inverse_transform(q)))
  print(name,'complete',flush=True)
 d=pd.DataFrame(preds); d.to_csv(out/'predictions.csv',index=False); pd.DataFrame(rows).to_csv(out/'fold_scores.csv',index=False); pd.DataFrame(losses).to_csv(out/'training_loss.csv',index=False); summary={}
 for name,z in d.groupby('feature'):
  per=[]
  for s,q in z.groupby('seed'):
   per.append(dict(seed=int(s),accuracy=accuracy_score(q.actual,q.predicted),macro_f1=f1_score(q.actual,q.predicted,average='macro'),confusion_matrix=confusion_matrix(q.actual,q.predicted,labels=['wood','steel','glass','plastic']).tolist()))
  summary[name]=dict(per_seed=per,mean_accuracy=float(np.mean([v['accuracy'] for v in per])),mean_macro_f1=float(np.mean([v['macro_f1'] for v in per])),pooled_confusion_matrix=confusion_matrix(z.actual,z.predicted,labels=['wood','steel','glass','plastic']).tolist())
 (out/'metrics.json').write_text(json.dumps(summary,indent=2)); (out/'folds.json').write_text(json.dumps(folds,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
