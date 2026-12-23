from pathlib import Path
from datetime import datetime
import hashlib, json, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd(); O=R/'reports/phase16c'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); O.mkdir(parents=True)
REPORT=R/'reports/REPORT_TO_CHATGPT.txt'
V1=R/'reports/phase10b/20261218_085835_066'; V2=R/'reports/phase16b/20261223_120249_668832'
files=[V1/'final_test_predictions.csv',V2/'test_predictions.csv',V2/'test_metrics.csv']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(g):
 a=g.actual.to_numpy(); p=g.prediction.to_numpy(); e=p-a
 return dict(samples=len(a),MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),R2=1-np.sum(e**2)/np.sum((a-a.mean())**2) if np.var(a)>0 else np.nan,bias=e.mean(),WAPE=100*np.abs(e).sum()/np.abs(a).sum())
def plot(name):
 plt.tight_layout(); plt.savefig(O/(name+'.png'),dpi=220,bbox_inches='tight'); plt.close()
def main():
 hashes={str(p):sha(p) for p in files}
 a,b,m=[pd.read_csv(p) for p in files]
 b['model']=b.model.replace({'TFT_717081_No_Weather':'TFT_No_Weather','TFT_905371_No_Soil':'TFT_No_Soil','TFT_031157_No_Cultivation':'TFT_No_Cultivation'})
 m['model']=m.model.replace({'TFT_717081_No_Weather':'TFT_No_Weather','TFT_905371_No_Soil':'TFT_No_Soil','TFT_031157_No_Cultivation':'TFT_No_Cultivation'})
 b=b[b.evaluation_set=='matched'].copy(); assert b.model.nunique()==20
 assert (b.groupby('model').size()==142).all(); assert not b.duplicated(['model','sample_id']).any()
 f=b[b.model=='TFT_Full'].copy(); keys=['province','season','year']; ref=f.set_index('sample_id').sort_index()
 for name,g in b.groupby('model'):
  g=g.set_index('sample_id').sort_index(); assert g.index.equals(ref.index); assert np.allclose(g.actual,ref.actual,atol=1e-10,rtol=0); assert g[keys].equals(ref[keys])
 print('V1 columns:',list(a.columns)); print('V1 models:',a.model.unique())
 a=a[a.model=='TFT_Full'].copy()
 if 'evaluation_set' in a: a=a[a.evaluation_set=='matched']
 if 'prediction' not in a and 'p50' in a: a['prediction']=a.p50
 if 'actual' not in a:
  for c in ['y_true','target_yield','yield_ton_ha']:
   if c in a: a['actual']=a[c]; break
 if 'prediction' not in a and 'y_pred' in a: a['prediction']=a.y_pred
 n=f[f.region=='red_river_delta']; assert len(a)==len(n)==66, (len(a),len(n))
 j=a[keys+['actual','prediction']].merge(n[keys+['actual','prediction']],on=keys,suffixes=('_v1','_v2'),validate='one_to_one'); assert len(j)==66; assert np.allclose(j.actual_v1,j.actual_v2,atol=1e-10,rtol=0)
 j.to_csv(O/'v1_v2_paired_north.csv',index=False,encoding='utf-8-sig')
 comp=pd.DataFrame([dict(version='V1',**metrics(a)),dict(version='V2',**metrics(n))]); comp.to_csv(O/'v1_v2_north_metrics.csv',index=False)
 m.to_csv(O/'all_test_metrics.csv',index=False,encoding='utf-8-sig')
 for cols in [['model','region'],['model','region','province'],['model','region','season'],['model','region','year']]:
  rows=[dict(zip(cols,k),**metrics(g)) for k,g in b.groupby(cols)]; pd.DataFrame(rows).to_csv(O/('errors_by_'+'_'.join(cols[1:])+'.csv'),index=False,encoding='utf-8-sig')
 rank=m[(m.evaluation_set=='matched')&(m.region=='all')].sort_values('MAE'); assert len(rank)==20
 for metric in ['MAE','RMSE','R2']:
  q=rank.sort_values(metric,ascending=metric!='R2'); plt.figure(figsize=(10,8)); plt.barh(q.model,q[metric]); plt.gca().invert_yaxis(); plt.xlabel(metric); plot('test_'+metric)
 plt.figure(figsize=(7,6)); plt.scatter(f.actual,f.prediction,alpha=.7); lo=min(f.actual.min(),f.prediction.min()); hi=max(f.actual.max(),f.prediction.max()); plt.plot([lo,hi],[lo,hi],'--'); plt.xlabel('Actual (t/ha)'); plt.ylabel('TFT Full P50 (t/ha)'); plot('actual_vs_predicted')
 q=f.sort_values('actual'); x=np.arange(len(q)); plt.figure(figsize=(12,5)); plt.fill_between(x,q.p10.to_numpy(),q.p90.to_numpy(),alpha=.25,label='P10-P90'); plt.plot(x,q.p50,label='P50'); plt.scatter(x,q.actual,s=9,label='Actual'); plt.legend(); plt.xlabel('Samples sorted by actual yield'); plt.ylabel('Yield (t/ha)'); plot('prediction_intervals')
 q=rank[rank.model.isin(['TFT_Full','TFT_No_Weather','TFT_No_Soil','TFT_No_Cultivation'])]; plt.figure(figsize=(8,4)); plt.barh(q.model,q.MAE); plt.xlabel('MAE (t/ha)'); plot('ablation')
 plt.figure(figsize=(7,4)); comp.set_index('version')[['MAE','RMSE']].plot.bar(ax=plt.gca(),rot=0); plt.ylabel('t/ha'); plot('v1_v2_north')
 f['absolute_error']=(f.prediction-f.actual).abs(); f.sort_values('absolute_error',ascending=False).to_csv(O/'tft_full_errors.csv',index=False,encoding='utf-8-sig')
 assert all(sha(Path(p))==h for p,h in hashes.items())
 summary=dict(phase='16C_V2_SUMMARY',complete=True,models=20,matched_samples=142,paired_north_samples=66,figures=len(list(O.glob('*.png'))),training_performed=False,source_hashes=hashes,report_path=str(O))
 (O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 text=json.dumps(summary,indent=2)+'\n\nPAIRED NORTH\n'+comp.to_string(index=False)+'\n\nTOP TFT ERRORS\n'+f.nlargest(5,'absolute_error')[keys+['actual','prediction','absolute_error']].to_string(index=False)+'\n\nSTATUS: PHASE 16C COMPLETE\n'
 REPORT.write_text(text,encoding='utf-8'); (O/'REPORT_TO_CHATGPT.txt').write_text(text,encoding='utf-8'); print(text)
if __name__=='__main__':
 try: main()
 except Exception:
  text=traceback.format_exc(); REPORT.write_text(text,encoding='utf-8'); print(text); raise
