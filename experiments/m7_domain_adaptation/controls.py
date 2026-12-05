"""Focused follow-up controls: phase-insensitive calibration, distance restriction,
matched CORAL scratch control, and symmetric training-schedule selection.
Run after run.py has written features.npz (does not read any outer scores).
"""
import argparse,io,zipfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
from models import CFRMLP
p=argparse.ArgumentParser();p.add_argument('--synthetic',required=True);p.add_argument('--cir',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);torch.set_num_threads(1)
d=dict(np.load(o/'features.npz'));y=d['target_labels'];g=d['target_orientation'];sy=d['source_labels'];sg=d['source_geometry'];dev=d['source_dev'];files=d['target_files'];seeds=[42,559,560];classes=['plastic','steel','wood']
pairs={k:(d[k+'_source'],d[k+'_target']) for k in ['raw','legacy','delta','ratio','raw_shape','delta_shape','raw_slope','delta_slope']}
with zipfile.ZipFile(a.cir) as z: r=dict(np.load(io.BytesIO(z.read('results_gcc/features.npz')),allow_pickle=False));q=pd.read_csv(z.open('results_gcc/diagnostics.csv'))
assert np.array_equal(r['files'],q.file.to_numpy());mask=np.isin(r['labels'],['Plastic (Window)','Metal(Fridge)','Wood(Door)']);assert np.array_equal(r['files'][mask],files)
log=lambda x:np.log10(np.maximum(np.abs(x),1e-12));h=r['H_full'];ang=r['receiver_orientation_deg'];ok=(q.median_abs_lag_residual_samples<=5)&(q.median_coherence>=.8);empty=r['labels']=='No object';b={v:np.median(log(h[empty&ok&(ang==v)]),axis=0) for v in np.unique(g)}
rob=log(h[mask])-np.stack([b[v] for v in g]);pairs['ratio_median']=(pairs['ratio'][0],rob);np.savez_compressed(o/'robust_reference_features.npz',source=pairs['ratio'][0],target=rob,source_labels=sy,target_labels=y,target_orientation=g,source_geometry=sg,source_dev=dev,files=files,frequencies=d['frequencies'])
with zipfile.ZipFile(a.synthetic) as z: m=pd.read_csv(z.open('synthetic_1000_long.csv')).drop_duplicates('geometry_id')
md=m[m.geometry_id<=200].copy();nearest=md.assign(diff=(md.dTarget-.4).abs()).sort_values('diff').head(50);near=dev&np.isin(sg,nearest.geometry_id);assert near.sum()==150
(o/'geometry_audit.json').write_text(json.dumps({'source_distance_range_m':[float(m.dTarget.min()),float(m.dTarget.max())],'nearest_50_distance_range_m':[float(nearest.dTarget.min()),float(nearest.dTarget.max())],'real_nominal_distance_m':.4,'source_thickness_range_m':[float(m.plateThickness.min()),float(m.plateThickness.max())],'source_theta_export_range':[float(m.thetaPlate.min()),float(m.thetaPlate.max())],'source_sweep_theta_unit':'rad (verified in production Java and model audit)'},indent=2))
rows=[];preds=[];search=[]
def f1(a,b):return f1_score(a,b,labels=[0,1,2],average='macro',zero_division=0)
def record(stage,method,k,al,seed,angle,te,pr,setting=''):
 rows.append(dict(stage=stage,method=method,feature=k,alignment=al,seed=seed,angle=angle,setting=setting,accuracy=accuracy_score(y[te],pr),macro_f1=f1(y[te],pr)))
 preds.extend(dict(stage=stage,method=method,feature=k,alignment=al,seed=seed,angle=angle,setting=setting,file=files[i],actual=classes[y[i]],predicted=classes[v]) for i,v in zip(te,pr))
def mp(c,p):
 l,v=np.linalg.eigh(c);return (v*np.maximum(l,1e-8)**p)@v.T
def cov(x):return .5*np.cov(x,rowvar=False)+.5*np.eye(77)
scalers={k:StandardScaler().fit(s[dev]) for k,(s,t) in pairs.items()};sx={k:scalers[k].transform(s[dev]) for k,(s,t) in pairs.items()};nsx={k:StandardScaler().fit_transform(pairs[k][0][near]) for k in ['raw','raw_shape','delta']}
def transform(k,tr,te,al,source=None):
 t=pairs[k][1];sc=StandardScaler().fit(t[tr]);x=sc.transform(t[tr]);z=sc.transform(t[te]);
 if al=='coral':
  A=mp(cov(x),-.5)@mp(cov(sx[k] if source is None else source),.5);x=x@A;z=z@A
 return x,z
def fit(x,yy,seed,init=None,lr=.001,epochs=60):
 torch.manual_seed(seed);model=CFRMLP(77,3)
 if init is not None:model.load_state_dict(init)
 opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-4);tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor(yy,dtype=torch.long)
 for _ in range(epochs):
  model.train()
  for ix in torch.randperm(len(yy)).split(32):
   opt.zero_grad();loss=nn.functional.cross_entropy(model(tx[ix]),ty[ix]);loss.backward();opt.step()
 return model
def predict(m,x):
 m.eval()
 with torch.no_grad():return m(torch.tensor(x,dtype=torch.float32)).argmax(1).numpy()
source={};nsource={}
for k in ['raw','raw_shape','delta','ratio_median']:
 for seed in seeds:
  source[k,seed]=fit(sx[k],sy[dev],seed).state_dict()
  if k in nsx:nsource[k,seed]=fit(nsx[k],sy[near],seed).state_dict()
print('controls: source models ready',flush=True)
# Main fixed CORAL matched control, which uses source covariance but no source labels in training.
# Additional schedule search is symmetric for scratch and transfer, both standard aligned.
configs=[(k,lr,ep) for k in ['raw','raw_shape','ratio_median'] for lr in [.001,.003] for ep in [60,120]]
# Weighted SVM pooling can select lower source-domain influence, rather than forcing equal weight.
svconfigs=[(k,c,ga) for k in ['raw','raw_shape','raw_slope','delta','ratio_median'] for c in [1,10,100] for ga in ['scale',.01]]
poolconfigs=[(k,c,ga,al,w) for k,c,ga in svconfigs for al in ['standard','coral'] for w in [.1,.5,1.]]
def nnrun(cfg,tr,te,seed,transfer):
 k,lr,ep=cfg;x,z=transform(k,tr,te,'standard');return predict(fit(x,y[tr],seed,source[k,seed] if transfer else None,lr,ep),z)
def svrun(cfg,tr,te,pooled):
 k,c,ga=cfg[:3];al,w=cfg[3:] if pooled else ('standard',0.);x,z=transform(k,tr,te,al)
 if pooled:return SVC(C=c,gamma=ga).fit(np.vstack([sx[k],x]),np.r_[sy[dev],y[tr]],sample_weight=np.r_[np.full(dev.sum(),w*len(tr)/dev.sum()),np.ones(len(tr))]).predict(z)
 return SVC(C=c,gamma=ga).fit(x,y[tr]).predict(z)
def select(cfgs,fn,inner,ang,method):
 vals=[]
 for cfg in cfgs:
  v=float(np.mean([f1(y[va],fn(cfg,tr,va)) for tr,va in inner]));vals.append(v);search.append(dict(angle=ang,method=method,config=json.dumps(cfg),inner_macro_f1=v))
 return cfgs[int(np.argmax(vals))]
for angle in np.unique(g):
 te=np.flatnonzero(g==angle);tr=np.flatnonzero(g!=angle);inner=[(tr[g[tr]!=v],tr[g[tr]==v]) for v in np.unique(g[tr])]
 for k in pairs:
  x,z=transform(k,tr,te,'coral')
  for seed in seeds:record('matched_control','scratch_with_source_covariance',k,'coral',seed,angle,te,predict(fit(x,y[tr],seed),z))
 for k in ['raw','raw_shape','delta']:
  x,z=transform(k,tr,te,'standard')
  for seed in seeds:record('distance','nearest_50_source_transfer',k,'standard',seed,angle,te,predict(fit(x,y[tr],seed,nsource[k,seed]),z))
 for al in ['standard','coral']:
  x,z=transform('ratio_median',tr,te,al)
  for seed in seeds:
   record('reference','scratch','ratio_median',al,seed,angle,te,predict(fit(x,y[tr],seed),z));record('reference','transfer','ratio_median',al,seed,angle,te,predict(fit(x,y[tr],seed,source['ratio_median',seed]),z))
  record('reference','svm_target','ratio_median',al,-1,angle,te,SVC(C=1,gamma='scale').fit(x,y[tr]).predict(z))
 for transfer in [False,True]:
  name='mlp_transfer' if transfer else 'mlp_scratch';cfg=select(configs,lambda c,t,v:nnrun(c,t,v,42,transfer),inner,angle,name)
  for seed in seeds:record('schedule_nested',name,cfg[0],'standard',seed,angle,te,nnrun(cfg,tr,te,seed,transfer),json.dumps(cfg))
 for pooled in [False,True]:
  name='svm_pooled' if pooled else 'svm_scratch';cfg=select(poolconfigs if pooled else svconfigs,lambda c,t,v:svrun(c,t,v,pooled),inner,angle,name);record('weight_nested',name,cfg[0],cfg[3] if pooled else 'standard',-1,angle,te,svrun(cfg,tr,te,pooled),json.dumps(cfg))
 print('controls angle complete',angle,flush=True)
 pd.DataFrame(rows).to_csv(o/'controls_scores.csv',index=False);pd.DataFrame(preds).to_csv(o/'controls_predictions.csv',index=False);pd.DataFrame(search).to_csv(o/'controls_search.csv',index=False)
D=pd.DataFrame(rows);D.groupby(['stage','method','feature','alignment'])[['accuracy','macro_f1']].mean().to_csv(o/'controls_summary.csv');D[D.stage.isin(['schedule_nested','weight_nested'])].groupby(['stage','method'])[['accuracy','macro_f1']].mean().to_csv(o/'controls_nested_summary.csv');print(D[D.stage.isin(['schedule_nested','weight_nested'])].groupby(['stage','method'])[['accuracy','macro_f1']].mean(),flush=True)
