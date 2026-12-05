#!/usr/bin/env python3
"""M7.4: estimate broadband CIR; test fixed geometry-informed time gate."""
import argparse,zipfile,io,re
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf
from scipy import signal,stats
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
import torch
from torch import nn

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--alignment',choices=['raw','gcc'],default='raw');args=p.parse_args();o=Path(args.out);o.mkdir(exist_ok=True,parents=True)
 z=zipfile.ZipFile(args.data);fs=48000;N=8192;f=np.fft.rfftfreq(N,1/fs);freq=np.r_[np.arange(500,801,25),np.arange(850,4001,50)];t=np.arange(-N//2,N//2)/fs;delay=(2*np.hypot(.4,.075)-.15)/343
 x,s=sf.read(io.BytesIO(z.read('transmitted_playback_14s.wav')));assert s==fs and x.ndim==1;x=x[2*fs:12*fs]
 taper=np.interp(f,[0,400,600,7500,8200,24000],[0,0,1,1,0,0]);ix=np.flatnonzero(abs(t-delay)<=.00065);di=np.flatnonzero(abs(t)<=.00055);gate=np.zeros(N);gate[ix]=signal.windows.tukey(len(ix),.5);dg=np.zeros(N);dg[di]=signal.windows.tukey(len(di),.5)
 def align(y,xx,method='raw'):
  if method=='raw':
   c=signal.correlate(y,xx,mode='valid',method='fft');e=signal.fftconvolve(y*y,np.ones(len(xx)),mode='valid');q=abs(c)/np.sqrt(np.maximum(e,1e-20)*np.dot(xx,xx))
  else:
   from scipy.fft import next_fast_len
   nfft=next_fast_len(len(y)+len(xx)-1);Y=np.fft.rfft(y,nfft);X=np.fft.rfft(xx,nfft);cf=Y*np.conj(X);mag=abs(cf);ff=np.fft.rfftfreq(nfft,1/fs);band=np.interp(ff,[0,400,600,7500,8200,24000],[0,0,1,1,0,0]);floor=np.median(mag[(ff>=600)&(ff<=7500)])*1e-3+1e-20
   # Partial PHAT: suppress dominant chirp while retaining some energy weighting.
   cc=np.fft.irfft(cf/(mag+floor)**.9*band,nfft)[:len(y)-len(xx)+1];q=abs(cc)/max(np.sqrt(np.mean(cc**2)),1e-20)
  j=int(np.argmax(q));frac=0.
  if 0<j<len(q)-1:
   den=q[j-1]-2*q[j]+q[j+1]
   if abs(den)>1e-12:frac=np.clip(.5*(q[j-1]-q[j+1])/den,-.5,.5)
  return j+frac,float(q[j])
 def H(xx,yy):
  _,px=signal.welch(xx,fs,nperseg=N,noverlap=N//2);_,xy=signal.csd(xx,yy,fs,nperseg=N,noverlap=N//2);_,py=signal.welch(yy,fs,nperseg=N,noverlap=N//2);return xy/np.maximum(px,px.max()*1e-6),abs(xy)**2/np.maximum(px*py,1e-30)
 def cir(h):return np.fft.fftshift(np.fft.irfft(h*taper,n=N))
 def feat(h):return np.interp(freq,f,np.log10(np.maximum(abs(h),1e-12)))
 rows=[];full=[];gated=[];ratio=[];hsave=[];early=[];late=[];lagtracks=[];blockq=[];complexfull=[];complexgate=[];coherence=[]
 for n in sorted(z.namelist()):
  if n.startswith(('__MACOSX','Old (ignore)')) or not n.lower().endswith('.wav') or '/' not in n:continue
  y,s=sf.read(io.BytesIO(z.read(n)));assert s==fs and y.ndim==1
  start,q=align(y,x[:fs]);lags=[];qs=[];centers=[]
  for b in range(20):
   k=b*fs//2;xx=x[k:k+fs//2];lo=max(0,int(start)+k-2400);hi=min(len(y),int(start)+k+len(xx)+2400)
   if hi-lo<len(xx):continue
   j,qb=align(y[lo:hi],xx,args.alignment);lags.append(lo+j-k);qs.append(qb);centers.append(k+len(xx)/2)
  lags=np.array(lags);qs=np.array(qs);centers=np.array(centers)
  # Robust line fit to per-block correlation delays, followed by one linear clock correction.
  ok=qs>=max(.15,np.median(qs)*.65)
  if ok.sum()<4:ok=np.ones(len(qs),bool)
  slope,intercept,_,_=stats.theilslopes(lags[ok],centers[ok]);res=lags-intercept-slope*centers
  tt=np.arange(len(x));pos=intercept+(1+slope)*tt;valid=(pos>=0)&(pos<=len(y)-1);xx=x[valid];yy=np.interp(pos[valid],np.arange(len(y)),y)
  h,c=H(xx,yy);mid=len(xx)//2;he,_=H(xx[:mid],yy[:mid]);hl,_=H(xx[mid:],yy[mid:]);hh=cir(h);he=cir(he);hl=cir(hl)
  env=abs(signal.hilbert(hh));ee=abs(signal.hilbert(he));el=abs(signal.hilbert(hl));pk=ix[np.argmax(env[ix])];pe=ix[np.argmax(ee[ix])];pl=ix[np.argmax(el[ix])];near=np.flatnonzero((t>=.0006)&(t<=.004));big=near[np.argmax(env[near])]
  hg=np.fft.rfft(np.fft.ifftshift(hh*gate));hd=np.fft.rfft(np.fft.ifftshift(hh*dg));full.append(feat(h));gated.append(feat(hg));ratio.append(feat(hg)-feat(hd));hsave.append(hh);early.append(he);late.append(hl);lagtracks.append(lags);blockq.append(qs);complexfull.append(np.interp(freq,f,h));complexgate.append(np.interp(freq,f,hg));coherence.append(np.interp(freq,f,c))
  rows.append(dict(file=n,label=n.split('/')[0],receiver_orientation_deg=int(re.search(r'\d+',n.split('/')[1]).group()),alignment=q,median_block_alignment=np.median(qs),clock_slope_ppm=slope*1e6,median_abs_lag_residual_samples=np.median(abs(res[ok])),lag_span_samples=np.ptp(lags),echo_peak_ms=t[pk]*1000,strongest_post_anchor_ms=t[big]*1000,peak_repeat_ms=abs(t[pe]-t[pl])*1000,gate_energy_db=10*np.log10(max(np.sum((hh*gate)**2),1e-30)/max(np.sum((hh*dg)**2),1e-30)),early_late_correlation=np.corrcoef(he[ix],hl[ix])[0,1],median_coherence=np.median(np.interp(freq,f,c)),aligned_samples=len(xx)))
  if len(rows)%25==0:print('processed',len(rows),flush=True)
 d=pd.DataFrame(rows);d.to_csv(o/'diagnostics.csv',index=False);A=dict(full_log_cfr=np.array(full),gated_log_cfr=np.array(gated),echo_anchor_log_ratio=np.array(ratio));np.savez_compressed(o/'features.npz',**A,H_full=complexfull,H_gated=complexgate,coherence=coherence,frequencies_hz=freq,labels=d.label.to_numpy(str),receiver_orientation_deg=d.receiver_orientation_deg.to_numpy(),files=d.file.to_numpy(str));np.savez_compressed(o/'impulse_responses.npz',time_s=t,full=hsave,early=early,late=late,gate=gate,anchor_gate=dg,files=d.file.to_numpy(str));print(d.groupby('label')[['gate_energy_db','peak_repeat_ms','early_late_correlation','strongest_post_anchor_ms','median_coherence','median_abs_lag_residual_samples']].median().to_string(),flush=True)
 # Fixed settings from original repository. Same grouped folds for all features.
 torch.set_num_threads(1);rows=[];preds=[]
 for subset,mask in [('four_materials',d.label!='No object'),('three_shared',~d.label.isin(['No object','Cloth']))]:
  labels,y=np.unique(d.label[mask],return_inverse=True);g=d.receiver_orientation_deg[mask].to_numpy();files=d.file[mask].to_numpy()
  for name,F in A.items():
   X=F[mask]
   for tr,te in LeaveOneGroupOut().split(X,y,g):
    sc=StandardScaler().fit(X[tr]);xt=sc.transform(X[tr]).astype('float32');xe=sc.transform(X[te]).astype('float32');pp=[('svm',-1,SVC(C=1,gamma='scale').fit(xt,y[tr]).predict(xe))]
    for seed in [42,559,560]:
     torch.manual_seed(seed);m=nn.Sequential(nn.Linear(77,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,len(labels)));opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.0001);tx=torch.from_numpy(xt);ty=torch.from_numpy(y[tr]).long()
     for ep in range(60):
      m.train()
      for idx in torch.randperm(len(tr)).split(32):opt.zero_grad();loss=nn.functional.cross_entropy(m(tx[idx]),ty[idx]);loss.backward();opt.step()
     m.eval();pp.append(('cfrmlp',seed,m(torch.from_numpy(xe)).argmax(1).detach().numpy()))
    for model,seed,pred in pp:
     rows.append(dict(subset=subset,feature=name,model=model,seed=seed,angle=g[te][0],accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average='macro')));preds.extend(dict(subset=subset,feature=name,model=model,seed=seed,file=files[i],angle=g[i],actual=labels[y[i]],predicted=labels[j]) for i,j in zip(te,pred))
 r=pd.DataFrame(rows);r.to_csv(o/'scores.csv',index=False);pd.DataFrame(preds).to_csv(o/'predictions.csv',index=False);print(r.groupby(['subset','feature','model']).accuracy.mean().to_string(),flush=True)
if __name__=='__main__':main()
