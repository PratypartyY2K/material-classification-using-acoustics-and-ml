"""Reproduce the reference diagnostic, check output completeness, and consolidate results."""
import argparse,zipfile,io,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import confusion_matrix
p=argparse.ArgumentParser();p.add_argument('--cir',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out)
with zipfile.ZipFile(a.cir) as z:d=dict(np.load(io.BytesIO(z.read('results_gcc/features.npz')),allow_pickle=False))
h=d['H_full'];lab=d['labels'];a=d['receiver_orientation_deg'];rows=[]
for ang in np.unique(a):
 x=h[(lab=='No object')&(a==ang)];agreement=np.abs(x.mean(0))/np.maximum(np.mean(np.abs(x),0),1e-12);resid=np.median([np.linalg.norm(x[i]-np.delete(x,i,axis=0).mean(0))/np.linalg.norm(x[i]) for i in range(len(x))]);rows.append({'angle':int(ang),'coherent_to_mean_magnitude_median':float(np.median(agreement)),'leave_one_reference_out_relative_complex_residual_median':float(resid)})
pd.DataFrame(rows).to_csv(o/'reference_repeatability.csv',index=False)
classes=['plastic','steel','wood'];combined=[];details=[];conf={};pair=[]
for pfile,sfile,stages in [('predictions.csv','fold_scores.csv',['outer']),('controls_predictions.csv','controls_scores.csv',['schedule_nested','weight_nested'])]:
 p=pd.read_csv(o/pfile);s=pd.read_csv(o/sfile)
 for stage in stages:
  for method,v in s[s.stage==stage].groupby('method'):
   assert set(v.angle)=={0,15,30,45,60};expected=5 if method.startswith('svm') else 15;assert len(v)==expected
   t=p[(p.stage==stage)&(p.method==method)];assert len(t)==expected*15;assert t.file.nunique()==75;assert not t.duplicated(['seed','file']).any();assert np.isclose((t.actual==t.predicted).mean(),v.accuracy.mean());assert set(t.actual)==set(classes)
   cm=confusion_matrix(t.actual,t.predicted,labels=classes);conf[stage+'_'+method]={'class_order':classes,'matrix':cm.tolist(),'predictions':len(t),'unique_recordings':75}
   combined.append(dict(protocol=stage,method=method,accuracy=v.accuracy.mean(),mean_fold_macro_f1=v.macro_f1.mean(),correct=int(np.trace(cm)),predictions=len(t),unique_recordings=75))
   for ang,gg in v.groupby('angle'):details.append(dict(protocol=stage,method=method,orientation=ang,accuracy=gg.accuracy.mean(),macro_f1=gg.macro_f1.mean()))
  w=s[s.stage==stage].pivot_table(index='angle',columns='method',values='accuracy')
  for target,transfer in [('mlp_scratch','mlp_transfer'),('svm_scratch','svm_pooled')]:
   if target in w and transfer in w:
    for ang,v in (w[transfer]-w[target]).items():pair.append(dict(protocol=stage,model=target.split('_')[0],orientation=ang,transfer_minus_target_accuracy=v))
pd.DataFrame(combined).to_csv(o/'all_nested_results.csv',index=False);pd.DataFrame(details).to_csv(o/'all_nested_by_orientation.csv',index=False);pd.DataFrame(pair).to_csv(o/'paired_orientation_deltas.csv',index=False);(o/'confusion_matrices.json').write_text(json.dumps(conf,indent=2));print(pd.DataFrame(combined).to_string(index=False));print('Completeness and prediction-level accuracy checks passed.')
