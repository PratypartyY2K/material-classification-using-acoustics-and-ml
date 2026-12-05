import argparse,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

def main():
 p=argparse.ArgumentParser(); p.add_argument('--setup',required=True);p.add_argument('--benchmark',required=True);p.add_argument('--predictions',required=True);p.add_argument('--out',default='m5_glass_results');a=p.parse_args();o=Path(a.out);o.mkdir(exist_ok=True,parents=True)
 k=['dTarget','plateThickness','thetaPlate','freq_hz']
 with zipfile.ZipFile(a.setup) as z:
  m=pd.read_csv(z.open('production200/salvage/synthetic_200_long.csv'));r=pd.read_csv(z.open('method1_rigid/COMSOL_Rigid50_All.txt'),sep=r'\s+',comment='%',header=None,names=k+['rr','ri'])
 with zipfile.ZipFile(a.benchmark) as z: folds=json.load(z.open('results/method1_rigid/R4_rigid_magnitude/folds.json'))
 m=m.merge(r,on=k,validate='many_to_one').sort_values(['geometry_id','materialID','freq_hz']);assert len(m)==15400 and m.groupby(['geometry_id','materialID']).size().eq(77).all();f=np.r_[np.arange(500,801,25),np.arange(850,4001,50)];assert np.all(m.freq_hz.to_numpy().reshape(-1,77)==f)
 g=m.geometry_id.to_numpy()[::77];y=m.materialID.to_numpy()[::77].astype(int);assert sorted(sum(folds,[]))==sorted(set(g));P=(m.pressure_real.to_numpy()+1j*m.pressure_imag.to_numpy()).reshape(-1,77);R=(m.rr.to_numpy()+1j*m.ri.to_numpy()).reshape(-1,77);D=P-R;A=abs(D);geom=m[k[:3]].iloc[::77].reset_index(drop=True)
 pairs=[]
 for i in range(1,5):
  for j in range(i+1,5):
   u,v=A[y==i],A[y==j];assert np.array_equal(g[y==i],g[y==j]);dist=np.linalg.norm(u-v,axis=1)/(np.linalg.norm(u,axis=1)+np.linalg.norm(v,axis=1)+1e-30);pairs.append(dict(pair=f'{i}-{j}',median=float(np.median(dist)),q25=float(np.quantile(dist,.25)),q75=float(np.quantile(dist,.75))))
 pd.DataFrame(pairs).to_csv(o/'pair_distances.csv',index=False)
 pred=pd.read_csv(a.predictions);glass=pd.DataFrame({'geometry_id':g[y==3],**{c:geom.loc[y==3,c].to_numpy() for c in k[:3]}}).merge(pred[pred.actual==3],on='geometry_id',validate='one_to_one');glass['as_steel']=(glass.tuned==2).astype(int);glass.to_csv(o/'glass_errors.csv',index=False)
 corr={c:float(spearmanr(glass[c],glass.as_steel).statistic) for c in k[:3]};(o/'geometry_correlations.json').write_text(json.dumps(corr,indent=2));print('pairs',pairs,flush=True);print('geometry correlations',corr,flush=True)
 floor=np.maximum(.01*np.sqrt(np.mean(abs(R)**2,axis=1,keepdims=True)),1e-15);N=D*np.conj(R)/(abs(R)**2+floor**2)
 feats={'magnitude':A,'log_magnitude':np.log10(np.maximum(A,1e-12)),'complex':np.c_[D.real,D.imag],'relative_magnitude':abs(N),'relative_complex':np.c_[N.real,N.imag],'low_500_800':A[:,f<=800],'mid_850_2000':A[:,(f>=850)&(f<=2000)],'high_2050_4000':A[:,f>2000]}
 rows=[];preds=[]
 pipe=Pipeline([('scale',StandardScaler()),('pca','passthrough'),('svm',SVC())]);grid={'scale':['passthrough',StandardScaler()],'pca':['passthrough',PCA(n_components=.95,svd_solver='full')],'svm__C':[.1,1,10,100],'svm__gamma':['scale',.001,.01,.1]}
 for i,fold in enumerate(folds,1):
  te=np.isin(g,fold);tr=~te; candidates=[]
  for name,x in feats.items():
   s=GridSearchCV(pipe,grid,cv=GroupKFold(4),scoring='f1_macro',n_jobs=1,error_score='raise').fit(x[tr],y[tr],groups=g[tr]);q=s.predict(x[te]);candidates.append((s.best_score_,name,q));rows.append(dict(fold=i,feature=name,inner_f1=s.best_score_,accuracy=accuracy_score(y[te],q),macro_f1=f1_score(y[te],q,average='macro'),params=str(s.best_params_)));preds.extend(dict(fold=i,feature=name,geometry_id=int(gg),actual=int(aa),predicted=int(bb)) for gg,aa,bb in zip(g[te],y[te],q))
  _,name,q=max(candidates,key=lambda t:t[0]);print('fold',i,'selected',name,flush=True);preds.extend(dict(fold=i,feature='inner_selected',geometry_id=int(gg),actual=int(aa),predicted=int(bb)) for gg,aa,bb in zip(g[te],y[te],q))
 pd.DataFrame(rows).to_csv(o/'fold_scores.csv',index=False);d=pd.DataFrame(preds);d.to_csv(o/'predictions.csv',index=False);summary={}
 for name,b in d.groupby('feature'):
  cm=confusion_matrix(b.actual,b.predicted,labels=[1,2,3,4]);summary[name]=dict(accuracy=accuracy_score(b.actual,b.predicted),macro_f1=f1_score(b.actual,b.predicted,average='macro'),glass_recall=cm[2,2]/50,glass_as_steel=int(cm[2,1]),confusion_matrix=cm.tolist())
 (o/'metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
