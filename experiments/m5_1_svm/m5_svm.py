"""Nested geometry-held-out SVM optimization; no final production test data used."""
import argparse,json,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV,GroupKFold
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

def main():
 p=argparse.ArgumentParser(); p.add_argument('--setup',required=True); p.add_argument('--benchmark',required=True); p.add_argument('--out',default='m5_svm_results'); args=p.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(args.setup) as z:
  m=pd.read_csv(z.open('production200/salvage/synthetic_200_long.csv')); k=['dTarget','plateThickness','thetaPlate','freq_hz']; r=pd.read_csv(z.open('method1_rigid/COMSOL_Rigid50_All.txt'),sep=r'\s+',comment='%',header=None,names=k+['rr','ri'])
 with zipfile.ZipFile(args.benchmark) as z: folds=json.load(z.open('results/method1_rigid/R4_rigid_magnitude/folds.json'))
 m=m.merge(r,on=k,validate='many_to_one'); assert len(m)==15400; m=m.sort_values(['geometry_id','materialID','freq_hz']); groups=m.groupby(['geometry_id','materialID'],sort=True); assert groups.size().eq(77).all(); assert m.groupby('geometry_id').materialID.nunique().eq(4).all(); freq=np.r_[np.arange(500,801,25),np.arange(850,4001,50)]; assert np.all(m.freq_hz.to_numpy().reshape(-1,77)==freq); g=m.geometry_id.to_numpy()[::77]; y=m.materialID.to_numpy()[::77].astype(int); assert sorted(sum(folds,[]))==sorted(set(g)); x=np.abs((m.pressure_real.to_numpy()+1j*m.pressure_imag.to_numpy())-(m.rr.to_numpy()+1j*m.ri.to_numpy())).reshape(-1,77); assert np.isfinite(x).all()
 pipe=Pipeline([('scale',StandardScaler()),('pca','passthrough'),('svm',SVC())]); grid={'scale':['passthrough',StandardScaler()],'pca':['passthrough',PCA(n_components=.95,svd_solver='full')],'svm__C':[.1,1,10,100],'svm__gamma':['scale',.001,.01,.1]}; rows=[]; preds=[]
 for i,f in enumerate(folds,1):
  te=np.isin(g,f); tr=~te; search=GridSearchCV(pipe,grid,cv=GroupKFold(4),scoring='f1_macro',n_jobs=1,error_score='raise'); search.fit(x[tr],y[tr],groups=g[tr]); base=Pipeline([('scale',StandardScaler()),('svm',SVC())]).fit(x[tr],y[tr]); b=base.predict(x[te]); t=search.predict(x[te]); row={'fold':i,'baseline_accuracy':accuracy_score(y[te],b),'tuned_accuracy':accuracy_score(y[te],t),'baseline_f1':f1_score(y[te],b,average='macro'),'tuned_f1':f1_score(y[te],t,average='macro'),'inner_f1':search.best_score_,'params':str(search.best_params_)}; rows.append(row); print(row,flush=True)
  preds.extend(dict(fold=i,geometry_id=int(gg),actual=int(a),baseline=int(bb),tuned=int(tt)) for gg,a,bb,tt in zip(g[te],y[te],b,t))
 pd.DataFrame(rows).to_csv(out/'fold_scores.csv',index=False); d=pd.DataFrame(preds); d.to_csv(out/'predictions.csv',index=False); summary={k:{'accuracy':accuracy_score(d.actual,d[k]),'macro_f1':f1_score(d.actual,d[k],average='macro'),'confusion_matrix':confusion_matrix(d.actual,d[k],labels=[1,2,3,4]).tolist()} for k in ['baseline','tuned']}; (out/'metrics.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
