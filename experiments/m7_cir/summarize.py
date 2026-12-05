"""Summarize measured CIRs and fixed-gate diagnostic (run after run.py)."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1] if len(sys.argv)>1 else 'results'); d=pd.read_csv(p/'diagnostics.csv');r=np.load(p/'impulse_responses.npz'); t=r['time_s']*1000;h=r['full'];gate=r['gate'];dg=r['anchor_gate'];expected=(2*np.hypot(.4,.075)-.15)/343*1000
mask=(t>=-1)&(t<=6);anchor=np.sqrt(np.sum((h*dg)**2,axis=1));env=np.abs(signal.hilbert(h,axis=1))/np.maximum(anchor[:,None],1e-15)
d['strongest_peak_in_gate']=abs(d.strongest_post_anchor_ms-expected)<=.65;d['half_peaks_agree_025ms']=d.peak_repeat_ms<=.25;d['half_waveform_corr_ge_05']=d.early_late_correlation>=.5
s=d.groupby('label').agg(n=('file','size'),median_gate_energy_db=('gate_energy_db','median'),gate_energy_q25=('gate_energy_db',lambda x:x.quantile(.25)),gate_energy_q75=('gate_energy_db',lambda x:x.quantile(.75)),median_peak_ms=('echo_peak_ms','median'),median_strongest_post_anchor_ms=('strongest_post_anchor_ms','median'),strongest_peak_in_gate_n=('strongest_peak_in_gate','sum'),median_half_peak_difference_ms=('peak_repeat_ms','median'),half_peaks_agree_n=('half_peaks_agree_025ms','sum'),median_half_correlation=('early_late_correlation','median'),half_correlation_ge_05_n=('half_waveform_corr_ge_05','sum'),median_coherence=('median_coherence','median'),median_clock_slope_ppm=('clock_slope_ppm','median'),median_lag_residual=('median_abs_lag_residual_samples','median'))
s.to_csv(p/'summary_by_material.csv');print(s.to_string())
angles=d.groupby(['receiver_orientation_deg','label']).gate_energy_db.median().unstack();angles.to_csv(p/'gate_energy_by_angle.csv');print('\nMedian gate energy relative to anchor (dB):\n',angles.to_string())
ref=angles['No object'];diff=angles.subtract(ref,axis=0).drop(columns='No object');diff.to_csv(p/'gate_energy_vs_empty_by_angle.csv');print('\nAngle-matched difference versus empty (dB):\n',diff.to_string())
print('\nDiagnostics overall:');print(d[['clock_slope_ppm','median_abs_lag_residual_samples','median_coherence','peak_repeat_ms','early_late_correlation']].describe().to_string());print('coherence < .8',sum(d.median_coherence<.8),'lag residual > 5 samples',sum(d.median_abs_lag_residual_samples>5))
# Compare same original five recordings for each angle, summarize medians rather than implying independent samples.
fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
for name in sorted(d.label.unique()):
 a=np.median(env[d.label==name],axis=0);ax.plot(t[mask],a[mask],label=name,lw=1.7)
ax.axvspan(expected-.65,expected+.65,alpha=.12,label='Fixed echo gate');ax.axvline(expected,ls='--',lw=1);ax.axvline(0,ls=':',lw=1);ax.set(xlabel='Delay relative to correlation alignment anchor (ms)',ylabel='Median normalized CIR envelope',title='Measured broadband impulse responses: median across 25 recordings per class');ax.legend(ncol=2);ax.grid(alpha=.2);fig.savefig(p/'cir_envelopes.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5),layout='constrained');names=sorted(d.label.unique());ax.boxplot([d[d.label==n].gate_energy_db for n in names],tick_labels=names,showmeans=True);ax.set(ylabel='Gate energy / anchor energy (dB)',title='Reflection-window energy, including no-object control');ax.grid(axis='y',alpha=.2);fig.savefig(p/'gate_energy.png',dpi=180);plt.close(fig)
if (p/'scores.csv').exists():
 sc=pd.read_csv(p/'scores.csv');print('\nMean scores:\n',sc.groupby(['subset','feature','model'])[['accuracy','macro_f1']].mean().to_string());print('\nThree-class by angle:\n',sc[sc.subset=='three_shared'].groupby(['feature','model','angle']).accuracy.mean().unstack().to_string());sc.groupby(['subset','feature','model'])[['accuracy','macro_f1']].mean().to_csv(p/'mean_scores.csv')
