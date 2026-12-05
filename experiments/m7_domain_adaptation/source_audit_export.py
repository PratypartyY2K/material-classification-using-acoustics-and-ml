"""Source development-only classification diagnostic and candidate model export.
No synthetic reserved-test data or new real test data are used.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
from sklearn.svm import SVC
from models import CFRMLP
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);torch.set_num_threads(1)
d=dict(np.load(o/'features.npz'));y=d['target_labels'];g=d['target_orientation'];sy=d['source_labels'];sg=d['source_geometry'];dev=d['source_dev'];classes=['plastic','steel','wood'];seeds=[42,559,560]
pairs={k:(d[k+'_source'],d[k+'_target']) for k in ['raw','legacy','delta','ratio','raw_shape','delta_shape','raw_slope','delta_slope']}
def fit(x,y,seed,init=None,epochs=60):
 torch.manual_seed(seed);model=CFRMLP(77,3)
 if init is not None:model.load_state_dict(init)
 opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4);tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.long)
 for ep in range(epochs):
  model.train()
  for ix in torch.randperm(len(y)).split(32):
   opt.zero_grad();loss=nn.functional.cross_entropy(model(tx[ix]),ty[ix]);loss.backward();opt.step()
 return model
def predict(model,x):
 model.eval()
 with torch.no_grad():return model(torch.tensor(x,dtype=torch.float32)).argmax(1).numpy()
geom=np.unique(sg[dev]);np.random.default_rng(559).shuffle(geom);rows=[]
for k,(s,t) in pairs.items():
 for fold,v in enumerate(np.array_split(geom,5),1):
  tr=dev&~np.isin(sg,v);te=dev&np.isin(sg,v);sc=StandardScaler().fit(s[tr]);xt=sc.transform(s[tr]);xe=sc.transform(s[te]);assert tr.sum()==480 and te.sum()==120
  for model,pred in [('svm',SVC(C=100,gamma='scale').fit(xt,sy[tr]).predict(xe)),('cfrmlp',predict(fit(xt,sy[tr],42),xe))]:
   rows.append(dict(feature=k,fold=fold,model=model,accuracy=accuracy_score(sy[te],pred),macro_f1=f1_score(sy[te],pred,average='macro',labels=[0,1,2],zero_division=0)))
 print('source audit',k,flush=True)
pd.DataFrame(rows).to_csv(o/'source_development_scores.csv',index=False);pd.DataFrame(rows).groupby(['feature','model'])[['accuracy','macro_f1']].mean().to_csv(o/'source_development_summary.csv')
# Development-only candidate fits, for independent physical-object evaluation later.
ck=o/'candidate_models';ck.mkdir(exist_ok=True)
for k in ['raw','raw_shape']:
 s,t=pairs[k];ss=StandardScaler().fit(s[dev]);ts=StandardScaler().fit(t)
 for seed in seeds:
  src=fit(ss.transform(s[dev]),sy[dev],seed);scratch=fit(ts.transform(t),y,seed);transfer=fit(ts.transform(t),y,seed,src.state_dict())
  for mode,model in [('real_only',scratch),('source_pretrained',transfer)]:
   torch.save({'weights':model.state_dict(),'classes':classes,'num_features':77,'frequencies_hz':d['frequencies'].tolist(),'scaler_mean':ts.mean_.tolist(),'scaler_scale':ts.scale_.tolist(),'feature':k,'mode':mode,'seed':seed,'epochs':60,'learning_rate':.001,'source_development_only':True,'target_training_n':75,'evaluation_status':'candidate fit on all target development recordings; not independently evaluated'},ck/f'{mode}_{k}_{seed}.pt')
print('candidate networks exported',flush=True)
# Fixed diagnostic SVM candidates using the derivative representation chosen consistently in main inner CV.
s,t=pairs['raw_slope'];ss=StandardScaler().fit(s[dev]);ts=StandardScaler().fit(t);xt=ts.transform(t);xs=ss.transform(s[dev]);
for mode,model in [('real_only',SVC(C=1,gamma='scale').fit(xt,y)),('pooled',SVC(C=1,gamma='scale').fit(np.vstack([xs,xt]),np.r_[sy[dev],y],sample_weight=np.r_[np.full(dev.sum(),len(y)/dev.sum()),np.ones(len(y))]))]:
 joblib.dump({'model':model,'target_scaler':ts,'classes':classes,'frequencies_hz':d['frequencies'].tolist(),'feature':'raw_slope','derivative_definition':'100 * np.gradient(log_magnitude, frequencies_hz, axis=1)','evaluation_status':'candidate fit on all target development recordings; not independently evaluated'},ck/f'svm_{mode}_raw_slope.joblib')
