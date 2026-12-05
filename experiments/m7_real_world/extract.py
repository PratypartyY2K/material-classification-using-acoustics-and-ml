import zipfile,io,re,sys
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf
from scipy import signal
from sklearn.model_selection import LeaveOneGroupOut,StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix
z=zipfile.ZipFile(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
freq=np.r_[np.arange(500,801,25),np.arange(850,4001,50)]; fs=12000
def load(n):
 x,s=sf.read(io.BytesIO(z.read(n))); return x,s
x,s=load('transmitted_playback_14s.wav'); x=signal.resample_poly(x,1,4)[2*fs:12*fs]; rows=[]; H=[]; P=[]; C=[]
for n in sorted(z.namelist()):
 if n.startswith(('__MACOSX','Old (ignore)')) or not n.lower().endswith('.wav') or '/' not in n: continue
 y,s=load(n); raw=y; y=y if y.ndim==1 else y[:,0]; y=signal.resample_poly(y,fs,np.gcd(fs,s)) if False else signal.resample_poly(y,fs//np.gcd(fs,s),s//np.gcd(fs,s));
 # locate playback via cross-correlation using first 1 s of reference, normalized by local energy
 template=x[:fs]; corr=signal.correlate(y,template,mode='valid',method='fft'); energy=signal.fftconvolve(y*y,np.ones(len(template)),mode='valid'); score=abs(corr)/np.sqrt(np.maximum(energy,1e-20)*np.sum(template**2)); start=int(np.argmax(score)); q=float(score[start]);
 # independent late-window lag to diagnose sample-clock drift
 t=8*fs; template2=x[t:t+fs]; lo=max(0,start+t-2400); hi=min(len(y),start+t+fs+2400); cc=signal.correlate(y[lo:hi],template2,mode='valid',method='fft'); late=lo+int(np.argmax(abs(cc))) if len(cc) else start+t; drift=late-start-t
 # estimate transfer using aligned central portion, not claiming absolute propagation phase
 length=min(len(x),len(y)-start); xx=x[:length]; yy=y[start:start+length]; f,px=signal.welch(xx,fs,nperseg=2400,noverlap=1200); _,py=signal.welch(yy,fs,nperseg=2400,noverlap=1200); _,xy=signal.csd(xx,yy,fs,nperseg=2400,noverlap=1200); h=xy/np.maximum(px,1e-20); coh=abs(xy)**2/np.maximum(px*py,1e-30); ix=(freq/5).astype(int); H.append(h[ix]);P.append(np.log10(np.maximum(py[ix],1e-20)));C.append(coh[ix]); rows.append(dict(file=n,label=n.split('/')[0],angle=int(re.search(r'\d+',n.split('/')[1]).group()),sample_rate=s,channels=1 if raw.ndim==1 else raw.shape[1],duration=len(raw)/s,peak=float(np.max(abs(raw))),clip_fraction=float(np.mean(abs(raw)>=.999)),alignment=q,start_s=start/fs,aligned_seconds=length/fs,drift_samples_8s=drift,median_coherence=float(np.median(coh[ix]))))
df=pd.DataFrame(rows); H=np.array(H);P=np.array(P);C=np.array(C); df.to_csv(out/'quality.csv',index=False); np.savez_compressed(out/'features.npz',frequencies_hz=freq,H=H,log_received_psd=P,coherence=C,labels=df.label.to_numpy(str),angles=df.angle.to_numpy(),files=df.file.to_numpy(str)); print(df.groupby('label').agg(n=('file','size'),duration_min=('duration','min'),duration_max=('duration','max'),alignment=('alignment','median'),coherence=('median_coherence','median'),drift=('drift_samples_8s',lambda a:np.median(abs(a))),min_length=('aligned_seconds','min'),clip=('clip_fraction','max')).to_string()); print(df[['sample_rate','channels']].value_counts());
mask=df.label!='No object'; y=df.label[mask].to_numpy(); g=df.angle[mask].to_numpy(); logh=np.log10(np.maximum(abs(H),1e-12)); ref=np.array([np.median(logh[(df.label=='No object')&(df.angle==a)],axis=0) for a in df.angle]); feats={'received_log_psd':P,'log_transfer_magnitude':logh,'baseline_log_magnitude_ratio':logh-ref}; scores=[]; preds=[]
for name,A in feats.items():
 for protocol,cv in [('angle_held_out',LeaveOneGroupOut()),('random_stratified',StratifiedKFold(5,shuffle=True,random_state=559))]:
  pred=cross_val_predict(make_pipeline(StandardScaler(),SVC(C=1,gamma='scale')),A[mask],y,groups=g,cv=cv); scores.append(dict(feature=name,protocol=protocol,accuracy=accuracy_score(y,pred))); print(name,protocol,accuracy_score(y,pred),confusion_matrix(y,pred)); preds.extend(dict(feature=name,protocol=protocol,file=f,actual=a,predicted=b,angle=c) for f,a,b,c in zip(df.file[mask],y,pred,g))
pd.DataFrame(scores).to_csv(out/'scores.csv',index=False);pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False); np.savez_compressed(out/'derived_features.npz',frequencies_hz=freq,log_transfer_magnitude=logh,baseline_log_magnitude_ratio=logh-ref,labels=df.label.to_numpy(str),angles=df.angle.to_numpy(),files=df.file.to_numpy(str))
