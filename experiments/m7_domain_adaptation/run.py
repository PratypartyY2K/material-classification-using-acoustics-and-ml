import argparse, zipfile, io, json
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
from models import CFRMLP
p=argparse.ArgumentParser();p.add_argument('--synthetic',required=True);p.add_argument('--cir',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
with zipfile.ZipFile(a.synthetic) as z:
 m=pd.read_csv(z.open('synthetic_1000_long.csv'));r=pd.read_csv(z.open('rigid_250_long.csv'))
with zipfile.ZipFile(a.cir) as z:
 d=dict(np.load(io.BytesIO(z.read('results_gcc/features.npz')),allow_pickle=False));q=pd.read_csv(z.open('results_gcc/diagnostics.csv'))
f=d['frequencies_hz'];assert np.array_equal(f,np.r_[np.arange(500,801,25),np.arange(850,4001,50)])
m=m[m.materialID.isin([1,2,4])].sort_values(['geometry_id','materialID','freq_hz']);r=r.sort_values(['geometry_id','freq_hz']);assert len(m)==750*77 and len(r)==250*77
assert np.array_equal(m.freq_hz.to_numpy().reshape(-1,77),np.tile(f,(750,1)));assert np.array_equal(r.freq_hz.to_numpy().reshape(-1,77),np.tile(f,(250,1)))
sg=m.geometry_id.to_numpy().reshape(-1,77)[:,0];sy=np.array([{1:2,2:1,4:0}[i] for i in m.materialID.to_numpy().reshape(-1,77)[:,0]]);dev=sg<=200;assert dev.sum()==600
sp=(m.pressure_real.to_numpy()+1j*m.pressure_imag.to_numpy()).reshape(-1,77);rp=(r.pressure_real.to_numpy()+1j*r.pressure_imag.to_numpy()).reshape(-1,77);assert np.array_equal(r.geometry_id.to_numpy().reshape(-1,77)[:,0],np.arange(1,251));sr=rp[sg-1]
labels=d['labels'];mapping={'Plastic (Window)':0,'Metal(Fridge)':1,'Wood(Door)':2};keep=np.isin(labels,list(mapping));y=np.array([mapping[l] for l in labels[keep]]);g=d['receiver_orientation_deg'][keep];files=d['files'][keep];h=d['H_full'];assert np.array_equal(q.file.to_numpy(),d['files']);assert len(y)==75
quality=(q.median_abs_lag_residual_samples.to_numpy()<=5)&(q.median_coherence.to_numpy()>=.8);base=labels=='No object';angle=d['receiver_orientation_deg'];refs={ang:h[base&quality&(angle==ang)].mean(0) for ang in np.unique(g)};ref=np.stack([refs[ang] for ang in g]);h=h[keep]
log=lambda z:np.log10(np.maximum(np.abs(z),1e-12));shape=lambda z:z-z.mean(1,keepdims=True);slope=lambda z:np.gradient(z,f.astype(float),axis=1)*100
pairs={'raw':(log(sp),log(h)),'legacy':(log(sp-sr),log(h)),'delta':(log(sp-sr),log(h-ref)),'ratio':(log(sp)-log(sr),log(h)-log(ref)),'raw_shape':(shape(log(sp)),shape(log(h))),'delta_shape':(shape(log(sp-sr)),shape(log(h-ref))),'raw_slope':(slope(log(sp)),slope(log(h))),'delta_slope':(slope(log(sp-sr)),slope(log(h-ref)))}
assert all(np.isfinite(s).all() and np.isfinite(t).all() for s,t in pairs.values());np.savez_compressed(o/'features.npz',frequencies=f,source_labels=sy,source_geometry=sg,source_dev=dev,target_labels=y,target_orientation=g,target_files=files,**{f'{k}_{side}':v for k,pair in pairs.items() for side,v in zip(['source','target'],pair)})
(o/'audit.json').write_text(json.dumps({'source_development':int(dev.sum()),'source_holdout':int((~dev).sum()),'target':len(y),'reference_counts':{str(k):int((base&quality&(angle==k)).sum()) for k in refs},'target_outliers_retained':int((~quality[keep]).sum()),'reference_policy':'same-orientation empty calibration available at inference; no held-out material records used for preprocessing','phase_caveat':'GCC anchors are not verified common absolute direct arrivals'},indent=2))
seeds=[42,559,560];classes=['plastic','steel','wood'];rows=[];preds=[];search=[]
def score(a,b):return f1_score(a,b,labels=[0,1,2],average='macro',zero_division=0)
def rec(method,k,al,seed,ang,n,te,pr,stage='outer',setting=''):
 rows.append(dict(stage=stage,method=method,feature=k,alignment=al,seed=seed,angle=ang,train_n=n,setting=setting,accuracy=accuracy_score(y[te],pr),macro_f1=score(y[te],pr)))
 preds.extend(dict(stage=stage,method=method,feature=k,alignment=al,seed=seed,angle=ang,train_n=n,setting=setting,file=files[i],actual=classes[y[i]],predicted=classes[v]) for i,v in zip(te,pr))
def mp(c,p):
 l,v=np.linalg.eigh(c);return (v*np.maximum(l,1e-8)**p)@v.T
def cov(x):return .5*np.cov(x,rowvar=False)+.5*np.eye(x.shape[1])
scalers={k:StandardScaler().fit(s[dev]) for k,(s,t) in pairs.items()};sx={k:scalers[k].transform(s[dev]) for k,(s,t) in pairs.items()}
def transform(k,tr,te,al):
 t=pairs[k][1];sc=StandardScaler().fit(t[tr]);x=sc.transform(t[tr]);z=sc.transform(t[te]);
 if al=='coral':
  A=mp(cov(x),-.5)@mp(cov(sx[k]),.5);x=x@A;z=z@A
 return x,z
def fit(x,yy,seed,init=None,mode='full',lr=.001):
 torch.manual_seed(seed);model=CFRMLP(77,3)
 if init is not None:model.load_state_dict(init)
 if mode=='head':
  for layer in model.net[:-1]:layer.requires_grad_(False)
 elif mode=='partial':model.net[0].requires_grad_(False)
 opt=torch.optim.Adam(filter(lambda v:v.requires_grad,model.parameters()),lr=lr,weight_decay=1e-4);tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor(yy,dtype=torch.long)
 for _ in range(60):
  model.train()
  for ix in torch.randperm(len(yy)).split(32):
   opt.zero_grad();loss=nn.functional.cross_entropy(model(tx[ix]),ty[ix]);loss.backward();opt.step()
 return model
def pred(model,x):
 model.eval()
 with torch.no_grad():return model(torch.tensor(x,dtype=torch.float32)).argmax(1).numpy()
source={};svm={}
for k in pairs:
 svm[k]=SVC(C=100,gamma='scale').fit(sx[k],sy[dev])
 for seed in seeds:source[k,seed]=fit(sx[k],sy[dev],seed).state_dict()
 print('source',k,flush=True)
for k in pairs:
 for seed in seeds:
  model=CFRMLP(77,3);model.load_state_dict(source[k,seed]);rec('zero_shot_mlp',k,'source',seed,-1,0,np.arange(len(y)),pred(model,scalers[k].transform(pairs[k][1])),'diagnostic')
 rec('zero_shot_svm',k,'source',-1,-1,0,np.arange(len(y)),svm[k].predict(scalers[k].transform(pairs[k][1])),'diagnostic')
scand=[(k,c) for k in pairs for c in [1,10,100]];tcand=[(k,al,c) for k in pairs for al in ['standard','coral'] for c in [1,10,100]];mcand=[(k,.001) for k in pairs]+[('raw',.0003)];fcand=[(k,al,'full',.001) for k in pairs for al in ['standard','coral']]+[(k,'standard',mode,lr) for k in ['raw','delta','legacy'] for mode,lr in [('head',.001),('partial',.001),('full',.0003)]]
def subset(pool,k,seed,ang):
 rng=np.random.default_rng(1000+seed+int(ang));return np.sort(np.concatenate([rng.permutation(pool[(g[pool]==a)&(y[pool]==c)])[:k] for a in np.unique(g[pool]) for c in range(3)]))
def runsv(cfg,tr,te,transfer=False):
 if transfer:
  k,al,c=cfg;x,z=transform(k,tr,te,al);xx=np.vstack([sx[k],x]);yy=np.r_[sy[dev],y[tr]];w=np.r_[np.full(dev.sum(),len(tr)/dev.sum()),np.ones(len(tr))];return SVC(C=c,gamma='scale').fit(xx,yy,sample_weight=w).predict(z)
 k,c=cfg;x,z=transform(k,tr,te,'standard');return SVC(C=c,gamma='scale').fit(x,y[tr]).predict(z)
def runml(cfg,tr,te,seed,transfer=False):
 if transfer:
  k,al,mode,lr=cfg;x,z=transform(k,tr,te,al);return pred(fit(x,y[tr],seed,source[k,seed],mode,lr),z)
 k,lr=cfg;x,z=transform(k,tr,te,'standard');return pred(fit(x,y[tr],seed,lr=lr),z)
def select(candidates,fn,inner,ang,family):
 vals=[]
 for cfg in candidates:
  v=float(np.mean([score(y[va],fn(cfg,tr,va)) for tr,va in inner]));vals.append(v);search.append(dict(angle=ang,family=family,config=json.dumps(cfg),inner_macro_f1=v))
 return candidates[int(np.argmax(vals))]
for ang in np.unique(g):
 te=np.flatnonzero(g==ang);pool=np.flatnonzero(g!=ang);inner=[(pool[g[pool]!=v],pool[g[pool]==v]) for v in np.unique(g[pool])]
 choices={'svm_scratch':select(scand,lambda c,t,v:runsv(c,t,v),inner,ang,'svm_scratch'),'svm_pooled':select(tcand,lambda c,t,v:runsv(c,t,v,True),inner,ang,'svm_pooled'),'mlp_scratch':select(mcand,lambda c,t,v:runml(c,t,v,42),inner,ang,'mlp_scratch'),'mlp_transfer':select(fcand,lambda c,t,v:runml(c,t,v,42,True),inner,ang,'mlp_transfer')}
 for meth,cfg in choices.items():
  for seed in ([-1] if meth.startswith('svm') else seeds):
   pr=runsv(cfg,pool,te,meth=='svm_pooled') if meth.startswith('svm') else runml(cfg,pool,te,seed,meth=='mlp_transfer');rec(meth,cfg[0],cfg[1] if meth in ['svm_pooled','mlp_transfer'] else 'standard',seed,ang,60,te,pr,setting=json.dumps(cfg))
 for k in pairs:
  for al in ['standard','coral']:
   x,z=transform(k,pool,te,al);rec('aligned_source_svm',k,al,-1,ang,60,te,svm[k].predict(z),'fixed')
   for seed in seeds:
    model=CFRMLP(77,3);model.load_state_dict(source[k,seed]);rec('aligned_source_mlp',k,al,seed,ang,60,te,pred(model,z),'fixed');rec('full_transfer',k,al,seed,ang,60,te,runml((k,al,'full',.001),pool,te,seed,True),'fixed')
  for seed in seeds:rec('scratch',k,'standard',seed,ang,60,te,runml((k,.001),pool,te,seed),'fixed')
  rec('scratch_svm',k,'standard',-1,ang,60,te,runsv((k,1),pool,te),'fixed')
 for seed in seeds:
  for k in [1,2,5]:
   tr=subset(pool,k,seed,ang);n=len(tr)
   for feat in ['raw','raw_shape','delta']:
    rec('scratch',feat,'standard',seed,ang,n,te,runml((feat,.001),tr,te,seed),'budget')
    for al in ['standard','coral']:rec('full_transfer',feat,al,seed,ang,n,te,runml((feat,al,'full',.001),tr,te,seed,True),'budget')
 print('outer orientation complete',ang,choices,flush=True)
 pd.DataFrame(rows).to_csv(o/'fold_scores.csv',index=False);pd.DataFrame(preds).to_csv(o/'predictions.csv',index=False);pd.DataFrame(search).to_csv(o/'inner_search.csv',index=False)
D=pd.DataFrame(rows);D.groupby(['stage','method','feature','alignment','train_n'])[['accuracy','macro_f1']].mean().to_csv(o/'summary.csv');D[D.stage=='outer'].groupby('method')[['accuracy','macro_f1']].mean().to_csv(o/'nested_summary.csv');print(D[D.stage=='outer'].groupby('method')[['accuracy','macro_f1']].mean(),flush=True)
