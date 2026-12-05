import argparse,zipfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from models import CFRMLP
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
with zipfile.ZipFile(a.data) as z:
 assert z.testzip() is None
 m=pd.read_csv(z.open('synthetic_1000_long.csv'));r=pd.read_csv(z.open('rigid_250_long.csv'));w=pd.read_csv(z.open('synthetic_1000_spectra.csv'));geo=pd.read_csv(z.open('geometries_200.csv'));f=np.array(json.load(z.open('frequency_grid.json')));man=pd.concat([pd.read_csv(z.open(f'chunk{i:02d}/manifest.csv')) for i in range(1,21)]);assert all(z.read(f'chunk{i:02d}/VALIDATED').strip() for i in range(1,21))
k=['geometry_id','materialID','freq_hz'];rk=['geometry_id','freq_hz'];gc=['dTarget','plateThickness','thetaPlate'];assert m.shape==(77000,13) and r.shape==(19250,7) and w.shape==(1000,164);assert all(np.isfinite(v.select_dtypes('number')).all().all() for v in [m,r,w,geo,man]);assert not m.duplicated(k).any() and not r.duplicated(rk).any();assert set(m.geometry_id)==set(r.geometry_id)==set(range(1,251));assert set(m.materialID)=={1,2,3,4};assert m.groupby(k[:2]).size().eq(77).all() and r.groupby('geometry_id').size().eq(77).all();assert m.groupby('geometry_id').materialID.nunique().eq(4).all();assert np.array_equal(f,np.r_[np.arange(500,801,25),np.arange(850,4001,50)])
meta=m.drop(columns=['freq_hz','pressure_real','pressure_imag']).drop_duplicates();assert len(meta)==meta.case_id.nunique()==1000;pd.testing.assert_frame_equal(meta[meta.geometry_id>50].sort_values('case_id').reset_index(drop=True),man[meta.columns].sort_values('case_id').reset_index(drop=True),check_dtype=False);gm=meta[['geometry_id']+gc].drop_duplicates();assert len(gm)==250 and not gm.duplicated(gc).any();pd.testing.assert_frame_equal(gm[gm.geometry_id>50].sort_values('geometry_id').reset_index(drop=True),geo[gm.columns].sort_values('geometry_id').reset_index(drop=True),check_dtype=False);assert set(geo[geo.split=='development'].geometry_id)==set(range(51,201));assert set(geo[geo.split!='development'].geometry_id)==set(range(201,251))
m=m.merge(r,on=rk+gc,suffixes=('','_r'),validate='many_to_one').sort_values(k);assert len(m)==77000 and np.all(m.freq_hz.to_numpy().reshape(-1,77)==f);g=m.geometry_id.to_numpy()[::77];y=m.materialID.to_numpy()[::77].astype(int)-1;ids=m.case_id.to_numpy()[::77];P=(m.pressure_real.to_numpy()+1j*m.pressure_imag.to_numpy()).reshape(-1,77);R=(m.pressure_real_r.to_numpy()+1j*m.pressure_imag_r.to_numpy()).reshape(-1,77);w=w.set_index('case_id').loc[ids];assert np.allclose(w[[f'p_re_{v:g}' for v in f]],P.real,rtol=1e-12,atol=1e-15) and np.allclose(w[[f'p_im_{v:g}' for v in f]],P.imag,rtol=1e-12,atol=1e-15);assert np.array_equal(w.geometry_id,g) and np.array_equal(w.materialID,y+1)
X=np.log10(np.maximum(abs(P-R),1e-12));d=np.flatnonzero(g<=200);t=np.flatnonzero(g>200);assert len(d)==800 and len(t)==200;print('AUDIT PASS; floor count',int((abs(P-R)<1e-12).sum()),flush=True);(o/'audit.json').write_text(json.dumps({'status':'PASS','material':1000,'rigid':250,'geometries':250,'frequencies':77,'chunks':20,'floor_count':int((abs(P-R)<1e-12).sum()),'checks':'finite, keys, geometry, manifests, frequency, wide pressure, reference match, split'},indent=2));np.savez_compressed(o/'features.npz',X=X,labels=np.array(['wood','steel','glass','plastic'])[y],groups=g,frequencies_hz=f,case_ids=ids,source='comsol_rigid_log_magnitude',split=np.where(g<=200,'development','test'))
pipe=Pipeline([('scale',StandardScaler()),('pca','passthrough'),('svm',SVC())]);grid={'scale':['passthrough',StandardScaler()],'pca':['passthrough',PCA(.95,svd_solver='full')],'svm__C':[.1,1,10,100],'svm__gamma':['scale',.001,.01,.1]}
def mlp(tr,te,seed):
 torch.manual_seed(seed);sc=StandardScaler().fit(X[tr]);xx=torch.tensor(sc.transform(X[tr]),dtype=torch.float32);yy=torch.tensor(y[tr],dtype=torch.long);net=CFRMLP(77,4);opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001);loss=torch.nn.CrossEntropyLoss()
 for ep in range(60):
  net.train()
  for ix in torch.randperm(len(xx)).split(32):
   opt.zero_grad();v=loss(net(xx[ix]),yy[ix]);v.backward();opt.step()
 net.eval()
 with torch.no_grad(): q=net(torch.tensor(sc.transform(X[te]),dtype=torch.float32)).argmax(1).numpy()
 return q,net,sc
rows=[];preds=[];seeds=[42,559,560]
def record(stage,fold,n,model,seed,te,q):
 rows.append(dict(stage=stage,fold=fold,train_geometries=n,model=model,seed=seed,accuracy=accuracy_score(y[te],q),macro_f1=f1_score(y[te],q,average='macro')));preds.extend(dict(stage=stage,fold=fold,train_geometries=n,model=model,seed=seed,geometry_id=int(gg),case_id=int(cc),actual=int(aa+1),predicted=int(bb+1)) for gg,cc,aa,bb in zip(g[te],ids[te],y[te],q))
for fold,(aa,bb) in enumerate(GroupKFold(5).split(X[d],y[d],g[d]),1):
 pool=np.unique(g[d[aa]]);np.random.default_rng(559+fold).shuffle(pool);te=d[bb]
 for n in [50,100,150,160]:
  tr=d[aa][np.isin(g[d[aa]],pool[:n])];sv=Pipeline([('scale',StandardScaler()),('pca',PCA(.95,svd_solver='full')),('svm',SVC(C=100,gamma='scale'))]).fit(X[tr],y[tr]);record('curve',fold,n,'svm',0,te,sv.predict(X[te]))
  for seed in [42]:
   q,_,_=mlp(tr,te,seed);record('curve',fold,n,'cfrmlp',seed,te,q)
 print('curve fold',fold,flush=True)
s=GridSearchCV(pipe,grid,cv=GroupKFold(5),scoring='f1_macro',n_jobs=1,error_score='raise').fit(X[d],y[d],groups=g[d]);print('selected',s.best_params_,s.best_score_,flush=True);pd.DataFrame(s.cv_results_).to_csv(o/'svm_search.csv',index=False);joblib.dump(s.best_estimator_,o/'svm.joblib');record('test',0,200,'svm',0,t,s.predict(X[t]))
for seed in seeds:
 q,net,sc=mlp(d,t,seed);record('test',0,200,'cfrmlp',seed,t,q);torch.save({'weights':net.state_dict(),'num_features':77,'classes':['wood','steel','glass','plastic'],'frequencies_hz':f.tolist(),'scaler_mean':sc.mean_.tolist(),'scaler_scale':sc.scale_.tolist(),'feature':'log10(max(abs(Pmaterial-Prigid),1e-12))','seed':seed},o/f'cfrmlp_{seed}.pt')
a=pd.DataFrame(rows);a.to_csv(o/'fold_scores.csv',index=False);b=pd.DataFrame(preds);b.to_csv(o/'predictions.csv',index=False);curve=a[a.stage=='curve'].groupby(['model','train_geometries'])[['accuracy','macro_f1']].mean();curve.to_csv(o/'learning_curve.csv');print(curve,flush=True);summary={}
for model,c in b[b.stage=='test'].groupby('model'):
 cm=confusion_matrix(c.actual,c.predicted,labels=[1,2,3,4]);summary[model]={'accuracy':accuracy_score(c.actual,c.predicted),'macro_f1_pooled':f1_score(c.actual,c.predicted,average='macro'),'confusion':cm.tolist(),'recall':(cm.diagonal()/cm.sum(1)).tolist(),'seed_scores':a[(a.stage=='test')&(a.model==model)].to_dict('records')}
summary['svm_selection']={'params':str(s.best_params_),'cv_macro_f1':s.best_score_};(o/'metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
