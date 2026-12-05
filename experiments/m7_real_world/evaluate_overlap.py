from pathlib import Path
import sys,numpy as np,pandas as pd,torch
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix
from torch import nn
p=Path(sys.argv[1]); d=pd.read_csv(p/'quality.csv'); a=np.load(p/'features.npz'); H=a['H']; logh=np.log10(np.maximum(abs(H),1e-12)); # exploratory threshold chosen from observed outliers
ok=(d.label=='No object')&(d.alignment>=.30)
ref=np.array([np.median(logh[ok&(d.angle==v)],axis=0) for v in d.angle]); A=logh-ref
np.savez_compressed(p/'screened_features.npz',frequencies_hz=a['frequencies_hz'],X_log_transfer=logh,X_baseline_log_ratio=A,X_received_log_psd=a['log_received_psd'],H=H,coherence=a['coherence'],labels=a['labels'],angles=a['angles'],files=a['files'],reference_eligible=ok.to_numpy())
rows=[]; predictions=[]; torch.set_num_threads(1)
for subset,mask in [('four_materials',d.label!='No object'),('three_shared_materials',~d.label.isin(['No object','Cloth']))]:
 y=d.label[mask].to_numpy(); g=d.angle[mask].to_numpy(); enc=LabelEncoder().fit(y); yy=enc.transform(y)
 for feature,F in [('log_transfer',logh),('screened_baseline_ratio',A),('received_log_psd',a['log_received_psd'])]:
  X=F[mask];
  for tr,te in LeaveOneGroupOut().split(X,y,g):
   sc=StandardScaler().fit(X[tr]); xt=sc.transform(X[tr]).astype('float32'); xe=sc.transform(X[te]).astype('float32'); pred=SVC(C=1,gamma='scale').fit(xt,yy[tr]).predict(xe); 
   for name,seed,prediction in [('svm',-1,pred)]:
    rows.append(dict(subset=subset,feature=feature,model=name,seed=seed,angle=g[te][0],accuracy=accuracy_score(yy[te],prediction),n=len(te)))
    predictions.extend(dict(subset=subset,feature=feature,model=name,seed=seed,angle=g[i],actual=y[i],predicted=enc.classes_[v]) for i,v in zip(te,prediction))
   for seed in [42,559,560]:
    torch.manual_seed(seed); model=nn.Sequential(nn.Linear(77,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,len(enc.classes_))); opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001); tx=torch.from_numpy(xt); ty=torch.from_numpy(yy[tr]).long()
    for ep in range(60):
     model.train()
     for ix in torch.randperm(len(tr)).split(32):
      opt.zero_grad(); loss=nn.functional.cross_entropy(model(tx[ix]),ty[ix]);loss.backward();opt.step()
    model.eval(); pred=model(torch.from_numpy(xe)).argmax(1).detach().numpy(); rows.append(dict(subset=subset,feature=feature,model='cfrmlp',seed=seed,angle=g[te][0],accuracy=accuracy_score(yy[te],pred),n=len(te))); predictions.extend(dict(subset=subset,feature=feature,model='cfrmlp',seed=seed,angle=g[i],actual=y[i],predicted=enc.classes_[v]) for i,v in zip(te,pred))
r=pd.DataFrame(rows);r.to_csv(p/'overlap_fold_scores.csv',index=False);pd.DataFrame(predictions).to_csv(p/'overlap_predictions.csv',index=False); print(r.groupby(['subset','feature','model']).accuracy.mean().to_string()); print('excluded',d[(d.label=='No object')&~ok].file.tolist())
