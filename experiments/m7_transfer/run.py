import argparse,io,zipfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
from sklearn.svm import SVC
from models import CFRMLP
p=argparse.ArgumentParser();p.add_argument('--synthetic',required=True);p.add_argument('--real',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
with zipfile.ZipFile(a.synthetic) as z: s=dict(np.load(io.BytesIO(z.read('results/features.npz'))))
with zipfile.ZipFile(a.real) as z: r=dict(np.load(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('screened_features.npz'))))))
classes=np.array(['plastic','steel','wood']); mapping={'Plastic (Window)':'plastic','Metal(Fridge)':'steel','Wood(Door)':'wood'}; sm=np.isin(s['labels'],classes); rm=np.isin(r['labels'],list(mapping)); assert np.array_equal(s['frequencies_hz'],r['frequencies_hz']); ys=np.searchsorted(classes,s['labels'][sm]); xs=s['X'][sm]; dev=s['split'][sm]=='development'; yr=np.searchsorted(classes,[mapping[v] for v in r['labels'][rm]]); xr=r['X_log_transfer'][rm]; g=r['angles'][rm]; files=r['files'][rm]; assert dev.sum()==600 and len(yr)==75 and np.isfinite(xr).all(); ss=StandardScaler().fit(xs[dev]); st=ss.transform(xs[dev]); se=ss.transform(xs[~dev]); seeds=[42,559,560]; rows=[]; predrows=[]
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
def train(model,x,y,seed,epochs=60,lr=.001,mode='full'):
 torch.manual_seed(seed); model.requires_grad_(True)
 if mode=='head':
  for layer in model.net[:-1]:layer.requires_grad_(False)
 if mode=='partial':model.net[0].requires_grad_(False)
 opt=torch.optim.Adam(filter(lambda v:v.requires_grad,model.parameters()),lr=lr,weight_decay=1e-4); tx=tensor(x); ty=torch.as_tensor(y,dtype=torch.long)
 for ep in range(epochs):
  model.train()
  for ix in torch.randperm(len(y)).split(32):
   opt.zero_grad(); loss=nn.functional.cross_entropy(model(tx[ix]),ty[ix]);loss.backward();opt.step()
 return model

def predict(model,x):
 model.eval()
 with torch.no_grad():return model(tensor(x)).argmax(1).numpy()
def record(name,seed,angle,n,y,p,idx=None):
 rows.append(dict(method=name,seed=seed,angle=angle,train_n=n,accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)))
 if idx is not None:predrows.extend(dict(method=name,seed=seed,angle=angle,train_n=n,file=files[i],actual=classes[t],predicted=classes[v]) for i,t,v in zip(idx,y,p))
for seed in seeds:
 torch.manual_seed(seed); src=train(CFRMLP(77,3),st,ys[dev],seed); state={k:v.detach().clone() for k,v in src.state_dict().items()};record('source_synthetic_test',seed,-1,600,ys[~dev],predict(src,se));torch.save({'weights':state,'classes':classes.tolist(),'scaler_mean':ss.mean_.tolist(),'scaler_scale':ss.scale_.tolist(),'num_features':77},o/f'source_{seed}.pt')
 record('zero_shot_source_scaler',seed,-1,0,yr,predict(src,ss.transform(xr)),np.arange(len(yr)))
 for angle in np.unique(g):
  te=np.flatnonzero(g==angle); pool=np.flatnonzero(g!=angle); rng=np.random.default_rng(1000+seed+int(angle)); blocks=[rng.permutation(pool[(g[pool]==ang)&(yr[pool]==c)]) for ang in np.unique(g[pool]) for c in range(3)]
  for k in [1,2,5]:
   tr=np.sort(np.concatenate([b[:k] for b in blocks])); assert len(tr)==12*k; ts=StandardScaler().fit(xr[tr]); xt=ts.transform(xr[tr]); xe=ts.transform(xr[te]); n=len(tr)
   record('source_target_scaler_only',seed,angle,n,yr[te],predict(src,xe),te)
   torch.manual_seed(seed); scratch=train(CFRMLP(77,3),xt,yr[tr],seed);record('scratch',seed,angle,n,yr[te],predict(scratch,xe),te)
   for mode in ['head','partial','full']:
    model=CFRMLP(77,3);model.load_state_dict(state);train(model,xt,yr[tr],seed,lr=.001,mode=mode);record('transfer_'+mode,seed,angle,n,yr[te],predict(model,xe),te)
   sv=SVC(C=1,gamma='scale').fit(xt,yr[tr]);record('svm_target',seed,angle,n,yr[te],sv.predict(xe),te)
 print('seed complete',seed,flush=True)
sv=SVC(C=100,gamma='scale').fit(st,ys[dev]);record('svm_source_synthetic_test',-1,-1,600,ys[~dev],sv.predict(se));record('svm_zero_shot',-1,-1,0,yr,sv.predict(ss.transform(xr)),np.arange(len(yr)))
d=pd.DataFrame(rows);d.to_csv(o/'fold_scores.csv',index=False);pd.DataFrame(predrows).to_csv(o/'predictions.csv',index=False);summary=d.groupby(['method','train_n'])[['accuracy','macro_f1']].mean();summary.to_csv(o/'summary.csv');print(summary.to_string())
