"""Nested grouped MLP optimization on rigid-compensated magnitude."""
import argparse,json,zipfile,itertools
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

def load(setup,benchmark):
 with zipfile.ZipFile(setup) as z:
  m=pd.read_csv(z.open('production200/salvage/synthetic_200_long.csv')); k=['dTarget','plateThickness','thetaPlate','freq_hz']; r=pd.read_csv(z.open('method1_rigid/COMSOL_Rigid50_All.txt'),sep=r'\s+',comment='%',header=None,names=k+['rr','ri'])
 with zipfile.ZipFile(benchmark) as z: folds=json.load(z.open('results/method1_rigid/R4_rigid_magnitude/folds.json'))
 m=m.merge(r,on=k,validate='many_to_one').sort_values(['geometry_id','materialID','freq_hz']); assert len(m)==15400; assert m.groupby(['geometry_id','materialID']).size().eq(77).all(); assert m.groupby('geometry_id').materialID.nunique().eq(4).all(); assert np.all(m.freq_hz.to_numpy().reshape(-1,77)==np.r_[np.arange(500,801,25),np.arange(850,4001,50)]); g=m.geometry_id.to_numpy()[::77]; y=m.materialID.to_numpy()[::77].astype(int)-1; assert sorted(sum(folds,[]))==sorted(set(g)); x=np.abs((m.pressure_real.to_numpy()+1j*m.pressure_imag.to_numpy())-(m.rr.to_numpy()+1j*m.ri.to_numpy())).reshape(-1,77); assert np.isfinite(x).all(); return x,y,g,folds

def predict(x,y,z,config,seed):
 width,drop,wd,lr,epochs=config; torch.manual_seed(seed); scaler=StandardScaler().fit(x); a=torch.tensor(scaler.transform(x),dtype=torch.float32); b=torch.tensor(y,dtype=torch.long); c=torch.tensor(scaler.transform(z),dtype=torch.float32); model=nn.Sequential(nn.Linear(77,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,4)); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd); loss=nn.CrossEntropyLoss(); model.train()
 for _ in range(epochs):
  opt.zero_grad(); l=loss(model(a),b); l.backward(); opt.step()
 model.eval()
 with torch.no_grad(): return model(c).argmax(1).numpy()

def main():
 p=argparse.ArgumentParser(); p.add_argument('--setup',required=True); p.add_argument('--benchmark',required=True); p.add_argument('--out',default='m5_mlp_results'); args=p.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1); x,y,g,folds=load(args.setup,args.benchmark); seeds=[559,560,561]; configs=list(itertools.product([32,64],[0.,.25],[0.,.01],[.001,.003],[60])); baseline=(64,0.,0.,.001,60); rows=[]; predictions=[]; searches=[]
 for i,f in enumerate(folds,1):
  te=np.isin(g,f); tr=~te; a,b,h=x[tr],y[tr],g[tr]; splits=list(GroupKFold(4).split(a,b,h)); scores=[]
  for cfg in configs:
   vals=[f1_score(b[v],predict(a[t],b[t],a[v],cfg,s),average='macro',labels=range(4),zero_division=0) for t,v in splits for s in seeds[:2]]; score=float(np.mean(vals)); scores.append(score); searches.append(dict(fold=i,config=str(cfg),inner_f1=score))
  best=configs[int(np.argmax(scores))]; print('fold',i,'best',best,'inner',max(scores),flush=True)
  for s in seeds:
   bp=predict(a,b,x[te],baseline,s); tp=predict(a,b,x[te],best,s); rows.append(dict(fold=i,seed=s,baseline_accuracy=accuracy_score(y[te],bp),tuned_accuracy=accuracy_score(y[te],tp),baseline_f1=f1_score(y[te],bp,average='macro'),tuned_f1=f1_score(y[te],tp,average='macro'),config=str(best))); predictions.extend(dict(fold=i,seed=s,geometry_id=int(gg),actual=int(yy+1),baseline=int(bb+1),tuned=int(tt+1)) for gg,yy,bb,tt in zip(g[te],y[te],bp,tp))
  pd.DataFrame(rows).to_csv(out/'fold_scores.csv',index=False); pd.DataFrame(searches).to_csv(out/'search.csv',index=False); pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
 d=pd.DataFrame(predictions); summary={}
 for col in ['baseline','tuned']:
  per=[dict(seed=int(s),accuracy=accuracy_score(q.actual,q[col]),macro_f1=f1_score(q.actual,q[col],average='macro')) for s,q in d.groupby('seed')]; summary[col]=dict(per_seed=per,mean_accuracy=float(np.mean([v['accuracy'] for v in per])),mean_macro_f1=float(np.mean([v['macro_f1'] for v in per])),pooled_confusion_matrix=confusion_matrix(d.actual,d[col],labels=[1,2,3,4]).tolist())
 (out/'metrics.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
