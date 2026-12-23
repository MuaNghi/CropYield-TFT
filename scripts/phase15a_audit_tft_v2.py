from pathlib import Path
from datetime import datetime
import json, hashlib, shutil, traceback
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/integrated_v2/20261223_090518_398605'
BASE=ROOT/'reports/phase14c/20261223_091917_308139'
OUT=ROOT/'reports/phase15a'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); OUT.mkdir(parents=True)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2)
    protected={}
    for folder in [ROOT/'reports/phase13a/20261223_090518_398605',BASE]:
        for item in read(folder/'output_manifest.json'):
            p=Path(item['file']); assert sha(p)==item['sha256'],p; protected[p]=item['sha256']
    schema=read(DATA/'feature_schema_v2_candidate.json'); target=schema['target']; num=schema['numeric_features']; cat=schema['categorical_features']
    panel=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','series_id']+num+cat+[target]); panel=panel[panel.year<=2021].set_index('sample_id')
    windows=pd.read_csv(DATA/'temporal_validation_manifest_candidate.csv'); frames=[]
    for r in windows.itertuples(index=False):
        x=panel.loc[[r.encoder_t3_sample_id,r.encoder_t2_sample_id,r.encoder_t1_sample_id,r.target_sample_id]].copy()
        assert x.series_id.nunique()==1 and list(x.year)==list(range(r.target_year-3,r.target_year+1))
        x[target]=[0.,0.,0.,float(x[target].iloc[-1])]; x['window_id']=str(r.target_sample_id); x['step']=np.arange(4); frames.append(x.reset_index(drop=True))
    va=pd.concat(frames,ignore_index=True); saved=pd.read_csv(BASE/'validation_predictions.csv'); assert len(saved)==94
    params=torch.load(Path(read(BASE/'summary.json')['model_path'])/'dataset_parameters.pt',map_location='cpu')
    def loader(frame):
        ds=TimeSeriesDataSet.from_parameters(params,frame,predict=True,stop_randomization=True)
        assert len(ds)==94 and target not in ds.reals and 'window_id' not in ds.categoricals
        return ds.to_dataloader(train=False,batch_size=32,num_workers=0)
    changed=va.copy(); changed[target]=np.where(changed.step.eq(3),changed[target]+100,123.)
    original,perturbed=loader(va),loader(changed); preds=[]; checks=[]; weights=[]
    for item in read(BASE/'model_registry.json'):
        model=TemporalFusionTransformer.load_from_checkpoint(item['checkpoint'],map_location='cpu'); model.eval()
        def predict(dl):
            result=model.predict(dl,mode='quantiles',return_index=True,trainer_kwargs={'accelerator':'cpu','devices':1,'logger':False,'enable_progress_bar':False})
            p=pd.DataFrame(result.output.detach().cpu().numpy().reshape(-1,3),columns=['p10','p50','p90']); p['sample_id']=result.index.window_id.astype(str).to_numpy()
            return saved[['sample_id']].merge(p,on='sample_id',validate='one_to_one')[['p10','p50','p90']].to_numpy()
        p=predict(original); q=predict(perturbed); diff=float(np.max(np.abs(p-q))); assert diff<=1e-5,diff; preds.append(p); checks.append({'seed':item['seed'],'label_perturbation_max_diff':diff})
        with torch.no_grad():
            for x,y in original:
                raw=model(x); interp=model.interpret_output(raw,reduction='none')
                for key,names in [('static_variables',model.static_variables),('encoder_variables',model.encoder_variables),('decoder_variables',model.decoder_variables),('attention',['t-3','t-2','t-1'])]:
                    a=interp[key].detach().cpu().numpy(); assert a.ndim==2 and a.shape[1]==len(names),(key,a.shape,names)
                    for j,name in enumerate(names): weights.append({'seed':item['seed'],'group':key,'variable':name,'weight_sum':float(np.nansum(a[:,j])),'samples':len(a)})
    replay=float(np.max(np.abs(np.mean(preds,axis=0)-saved[['p10','p50','p90']].to_numpy()))); assert replay<=1e-5,replay
    w=pd.DataFrame(weights).groupby(['group','variable'],as_index=False)[['weight_sum','samples']].sum(); w['mean_weight']=w.weight_sum/w.samples; w.to_csv(OUT/'xai_weights.csv',index=False)
    saved['absolute_error']=(saved.actual-saved.p50).abs(); saved['covered']=saved.actual.between(saved.p10,saved.p90); saved.sort_values('absolute_error',ascending=False).to_csv(OUT/'validation_error_audit.csv',index=False,encoding='utf-8-sig')
    for p,h in protected.items(): assert sha(p)==h,p
    summary={'phase':'15A_V2_TFT_REPLAY_XAI','complete':True,'replay_max_diff':replay,'label_checks':checks,'protected_files_verified':len(protected),'test_metrics_computed':False,'report_path':str(OUT)}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report=json.dumps(summary,indent=2)+'\n\nTOP XAI WEIGHTS\n'+w.sort_values('mean_weight',ascending=False).groupby('group').head(5).to_string(index=False)+'\n\nTOP ERRORS\n'+saved.nlargest(5,'absolute_error').to_string(index=False)
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(report,encoding='utf-8'); print(report); print('STATUS: V2 TFT AUDIT COMPLETE')
try: main()
except Exception:
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
finally: shutil.copyfile(OUT/'REPORT_TO_CHATGPT.txt',ROOT/'reports/REPORT_TO_CHATGPT.txt')
