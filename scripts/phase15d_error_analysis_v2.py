from pathlib import Path
import json, hashlib, traceback
from datetime import datetime
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/phase15d'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
OUT.mkdir(parents=True)
REPORT=ROOT/'reports/REPORT_TO_CHATGPT.txt'
RUNS={'14a':'20261223_091310_097299','14b':'20261223_091624_225158','14c':'20261223_091917_308139','15b':'20261223_095954_537172','No_Weather':'20261223_100737_717081_No_Weather','No_Soil':'20261223_101623_905371_No_Soil','No_Cultivation':'20261223_102706_031157_No_Cultivation'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    frames=[]; protected={}
    for name,run in RUNS.items():
        phase=name if name[0].isdigit() else '15c'
        folder=ROOT/'reports'/('phase'+phase)/run
        for item in json.loads((folder/'output_manifest.json').read_text(encoding='utf-8-sig')):
            p=Path(item['file']); assert sha(p)==item['sha256'],str(p); protected[p]=item['sha256']
        p=folder/'validation_predictions.csv'; d=pd.read_csv(p)
        assert p in protected
        if name=='14a': d=d[d.evaluation_set.eq('matched')].copy()
        elif name!='14b':
            d['model']={'14c':'TFT_Full','15b':'TFT_Compact'}.get(name,'TFT_'+name); d['prediction']=d.p50
        frames.append(d[['model','sample_id','region','province','season','year','actual','prediction']])
    d=pd.concat(frames,ignore_index=True); ref=d[d.model.eq('TFT_Full')].set_index('sample_id').sort_index()
    assert len(ref)==94 and ref.index.is_unique
    assert d.model.nunique()==20
    for model,g in d.groupby('model'):
        g=g.set_index('sample_id').sort_index(); assert g.index.equals(ref.index),model
        assert np.allclose(g.actual,ref.actual,rtol=0,atol=1e-6),model
        for c in ['region','province','season','year']: assert g[c].equals(ref[c]),(model,c)
    assert np.isfinite(d[['actual','prediction']]).all().all()
    d['error']=d.prediction-d.actual; d['absolute_error']=d.error.abs()
    rows=[]
    def metrics(g):
        y=g.actual.to_numpy(); e=g.error.to_numpy(); s=((y-y.mean())**2).sum()
        return dict(samples=len(g),MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),R2=1-(e**2).sum()/s if s>0 else np.nan,bias=e.mean(),WAPE=100*np.abs(e).sum()/np.abs(y).sum() if np.abs(y).sum()>0 else np.nan,median_AE=np.median(np.abs(e)))
    for model,g in d.groupby('model'):
        for scenario,h in [('all',g),('exclude_BenTre2020',g[~g.sample_id.eq('mekong_delta|MD0146')]),('exclude_two_TFT_errors',g[~g.sample_id.isin(['mekong_delta|MD0146','mekong_delta|MD0626'])])]:
            for region,k in [('all',h),*list(h.groupby('region'))]: rows.append(dict(model=model,scenario=scenario,region=region,**metrics(k)))
    m=pd.DataFrame(rows); m.to_csv(OUT/'sensitivity_metrics.csv',index=False)
    for cols in [['region','year'],['region','season'],['region','province']]:
        records=[dict(zip(['model']+cols,key),**metrics(g)) for key,g in d.groupby(['model']+cols)]
        pd.DataFrame(records).to_csv(OUT/('errors_by_'+'_'.join(cols)+'.csv'),index=False,encoding='utf-8-sig')
    d.to_csv(OUT/'validation_errors.csv',index=False,encoding='utf-8-sig')
    # Paired cluster bootstrap: resample province-season series, preserving within-series errors.
    wide=d.pivot(index='sample_id',columns='model',values='absolute_error').loc[ref.index]
    groups=ref.groupby(['region','province','season']).indices; keys=list(groups); rng=np.random.default_rng(42)
    comps=['GRU','LSTM','Ridge_history_matched','TFT_No_Weather','TFT_No_Soil','TFT_No_Cultivation','TFT_Compact']; boot={c:[] for c in comps}
    for _ in range(5000):
        ix=np.concatenate([groups[keys[i]] for i in rng.integers(0,len(keys),len(keys))]); z=wide.iloc[ix]
        for c in comps: boot[c].append((z.TFT_Full-z[c]).mean())
    b=pd.DataFrame([dict(comparator=c,delta_MAE=(wide.TFT_Full-wide[c]).mean(),CI_low=np.quantile(v,.025),CI_high=np.quantile(v,.975)) for c,v in boot.items()]); b.to_csv(OUT/'paired_bootstrap.csv',index=False)
    for p,h in protected.items(): assert sha(p)==h,str(p)
    summary=dict(phase='15D_V2_ERROR_ANALYSIS',models=d.model.nunique(),validation_samples=94,series_clusters=len(keys),bootstrap_replicates=5000,protected_files_verified=len(protected),test_metrics_computed=False,training_performed=False,complete=True,report_path=str(OUT))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    text=json.dumps(summary,indent=2)+'\n\nSENSITIVITY (ALL REGIONS)\n'+m[m.region.eq('all')].pivot(index='model',columns='scenario',values='MAE').to_string()+'\n\nPAIRED BOOTSTRAP (TFT Full minus comparator)\n'+b.to_string(index=False)
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(text,encoding='utf-8'); REPORT.write_text(text,encoding='utf-8'); print(text); print('STATUS: V2 ERROR ANALYSIS COMPLETE')
    (OUT/'output_manifest.json').write_text(json.dumps([dict(file=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file()],indent=2),encoding='utf-8')
if __name__=='__main__':
    try: main()
    except Exception:
        REPORT.write_text(traceback.format_exc(),encoding='utf-8'); raise
