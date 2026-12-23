from pathlib import Path
from datetime import datetime
import json, hashlib, os, traceback, shutil, copy, sys, subprocess, tempfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/integrated_v2/20261223_090518_398605'
FREEZE=ROOT/'reports/phase15e/20261223_115621_296551'
REG=ROOT/'reports/phase16a/20261223_115729_207228'
def ml_worker(tmp):
    import joblib
    tmp=Path(tmp)
    t,m,hist=[pd.read_csv(tmp/(key+'.csv'),float_precision='round_trip') for key in ['tabular','matched','history']]
    items=json.loads((tmp/'registry.json').read_text(encoding='utf-8'))
    predictions={}
    for a in items:
        name=a['model']; sub=hist if name=='Ridge_history_matched' else m if name=='Ridge_current_matched' else t
        if a['type']=='baseline':
            obj=joblib.load(a['file']); cols=obj['group_columns']; means=obj['group_means']; default=obj['global_mean']
            p=np.full(len(sub),default) if not cols else (sub[cols[0]].map(means).fillna(default).to_numpy() if len(cols)==1 else pd.Series(means.reindex(pd.MultiIndex.from_frame(sub[cols])).to_numpy()).fillna(default).to_numpy())
        else: p=np.mean([joblib.load(x['file']).predict(sub[a['features']]) for x in a['artifacts']],axis=0)
        predictions[name]=np.asarray(p,dtype=float).tolist()
    (tmp/'predictions.json').write_text(json.dumps(predictions,allow_nan=False),encoding='utf-8')

if len(sys.argv)>1 and sys.argv[1]=='_ml_worker':
    ml_worker(sys.argv[2]); sys.exit(0)

OUT=ROOT/'reports/phase16b'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
OUT.mkdir(parents=True)
REPORT=ROOT/'reports/REPORT_TO_CHATGPT.txt'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def main():
    import joblib
    protected={}
    for name in ['model_file_inventory.json','dataset_file_inventory.json']:
        for a in read(FREEZE/name): protected[ROOT/a['file']]=a['sha256']
    regs=read(REG/'verified_registry_v2.json')
    assert read(REG/'summary.json')['registry_integrity_passed']
    for r in regs:
        p=Path(r['registry_file']); assert sha(p)==r['registry_sha256']; assert read(p)==r['registry']
        for a in read(p.parent/'output_manifest.json'): protected[Path(a['file'])]=a['sha256']
    for p,h in protected.items(): assert sha(p)==h,p
    schema=read(DATA/'feature_schema_v2_candidate.json'); nums=schema['numeric_features']; cats=schema['categorical_features']; target=schema['target']; dyn=[c for c in nums if not c.startswith('soil_')]
    mode=sys.argv[1] if len(sys.argv)>1 else 'replay'
    assert mode in ['replay','test']
    if mode=='test':
        gate=Path(sys.argv[2]); g=read(gate); assert g['complete'] and g['mode']=='replay' and g['models']==20 and g['max_replay_difference']<=1e-5
        assert g['registry_sha256']==sha(REG/'verified_registry_v2.json')
    split='validation' if mode=='replay' else 'test'
    t=pd.read_csv(DATA/f'tabular_{split}_candidate.csv'); w=pd.read_csv(DATA/f'temporal_{split}_manifest_candidate.csv')
    assert (len(t),len(w))==((95,94) if mode=='replay' else (144,142))
    panel=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','series_id']+nums+cats).set_index('sample_id')
    m=t.set_index('sample_id').loc[w.target_sample_id].reset_index(); hist=m.copy(); hs=[]
    for lag in [3,2,1]:
        p=panel.loc[w[f'encoder_t{lag}_sample_id']]; assert np.array_equal(p.year,m.year-lag) and np.array_equal(p.series_id,m.series_id)
        hs.append(p[dyn].to_numpy(float))
        for c in dyn: hist[f'{c}_t{lag}']=p[c].to_numpy()
    h=np.stack(hs,axis=1); frames=[]; checks=[]
    def record(name,subset,p,folder,quant=None):
        assert len(p)==len(subset) and np.isfinite(p).all()
        d=subset[['sample_id','region','province','season','year']].copy(); d['actual']=subset[target].to_numpy(); d['prediction']=p; d['model']=name
        d['evaluation_set']='tabular' if len(subset)==len(t) else 'matched'
        if quant is not None: d[['p10','p50','p90']]=quant
        if mode=='replay':
            ref=pd.read_csv(folder/'validation_predictions.csv')
            if 'model' in ref: ref=ref[ref.model.eq(name)]
            if 'evaluation_set' in ref: ref=ref[ref.evaluation_set.eq(d.evaluation_set.iloc[0])]
            cols=['p10','p50','p90'] if quant is not None else ['prediction']; ref=ref.set_index('sample_id').loc[d.sample_id]; diff=float(np.max(np.abs(ref[cols].to_numpy()-d[cols].to_numpy())))
            assert np.allclose(ref.actual,d.actual,atol=1e-6,rtol=0) and diff<=1e-5,(name,diff)
            checks.append(dict(model=name,evaluation_set=d.evaluation_set.iloc[0],max_diff=diff))
        frames.append(d); print(mode,name,d.evaluation_set.iloc[0],flush=True)
    for r in regs:
        folder=Path(r['registry_file']).parent; phase=r['phase']; items=r['registry']
        if phase=='phase14a':
            with tempfile.TemporaryDirectory(prefix='cropyield_ml_') as tmp:
                tmp=Path(tmp)
                for key,sub in [('tabular',t),('matched',m),('history',hist)]:
                    sub.to_csv(tmp/(key+'.csv'),index=False)
                save(tmp/'registry.json',items)
                subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),str(Path(__file__).resolve()),'_ml_worker',str(tmp)],check=True)
                predictions=read(tmp/'predictions.json')
                for a in items:
                    name=a['model']; sub=hist if name=='Ridge_history_matched' else m if name=='Ridge_current_matched' else t
                    p=np.asarray(predictions[name],dtype=float)
                    record(name,sub,p,folder)
                    if len(sub)==len(t): record(name,m,p[pd.Index(sub.sample_id).get_indexer(m.sample_id)],folder)
        else:
            import torch
            torch.set_num_threads(2)
            os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
            if phase=='phase14b':
                from torch import nn
                class Recurrent(nn.Module):
                    def __init__(self,kind,d,s):
                        super().__init__(); self.rnn=getattr(nn,kind)(d,32,batch_first=True); self.head=nn.Sequential(nn.Linear(32+d+s,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))
                    def forward(self,h,c,s):
                        z,_=self.rnn(h); return self.head(torch.cat([z[:,-1],c,s],dim=1)).squeeze(-1)
                prep=joblib.load(Path(read(folder/'summary.json')['model_path'])/'preprocessing.joblib'); assert prep['dynamic']==dyn
                ds=prep['dynamic_scaler']; ss=prep['static_scaler']; enc=prep['encoder']; ys=prep['target_scaler']
                inputs=[torch.tensor(x,dtype=torch.float32) for x in [ds.transform(h.reshape(-1,len(dyn))).reshape(h.shape),ds.transform(m[dyn].to_numpy(float)),np.concatenate([ss.transform(m[prep['static']]),enc.transform(m[prep['categorical']])],axis=1)]]
                for a in items:
                    pp=[]
                    for x in a['artifacts']:
                        model=Recurrent(a['model'],a['dynamic_input_size'],a['static_input_size']); model.load_state_dict(torch.load(x['file'],map_location='cpu',weights_only=True)); model.eval()
                        with torch.no_grad(): pp.append(ys.inverse_transform(model(*inputs).numpy().reshape(-1,1)).ravel())
                    record(a['model'],m,np.mean(pp,axis=0),folder)
            else:
                from pytorch_forecasting import TimeSeriesDataSet,TemporalFusionTransformer
                params=torch.load(Path(read(folder/'summary.json')['model_path'])/'dataset_parameters.pt',map_location='cpu',weights_only=False)
                seq=[]
                for row in w.itertuples(index=False):
                    x=panel.loc[[row.encoder_t3_sample_id,row.encoder_t2_sample_id,row.encoder_t1_sample_id,row.target_sample_id]].copy(); x[target]=0.; x['window_id']=str(row.target_sample_id); x['step']=np.arange(4); seq.append(x.reset_index(drop=True))
                frame=pd.concat(seq,ignore_index=True)
                # Extend only the indexing encoder, preserving existing codes and all fitted feature transforms.
                params=copy.deepcopy(params); enc=params['categorical_encoders']['__group_id__window_id']; old=dict(enc.classes_); enc.fit(frame.window_id,overwrite=False); assert all(enc.classes_[k]==v for k,v in old.items())
                ds=TimeSeriesDataSet.from_parameters(params,frame,predict=True,stop_randomization=True); assert len(ds)==len(m) and target not in ds.reals and 'window_id' not in ds.categoricals
                dl=ds.to_dataloader(train=False,batch_size=32,num_workers=0); pp=[]
                for a in items:
                    model=TemporalFusionTransformer.load_from_checkpoint(a['checkpoint'],map_location='cpu'); model.eval(); result=model.predict(dl,mode='quantiles',return_index=True,trainer_kwargs={'accelerator':'cpu','devices':1,'logger':False,'enable_progress_bar':False}); q=pd.DataFrame(result.output.detach().cpu().numpy().reshape(-1,3),index=result.index.window_id.astype(str)); assert q.index.is_unique and set(q.index)==set(m.sample_id); pp.append(q.loc[m.sample_id].to_numpy())
                q=np.mean(pp,axis=0); name='TFT_Full' if phase=='phase14c' else 'TFT_Compact' if phase=='phase15b' else 'TFT_'+r['run'].split('_',2)[2]
                record(name,m,q[:,1],folder,q)
    d=pd.concat(frames,ignore_index=True); assert d.model.nunique()==20 and len(d)==20*len(m)+11*len(t)
    for p,hsh in protected.items(): assert sha(p)==hsh,p
    summary=dict(phase='16B_V2_EVALUATION',mode=mode,models=20,complete=True,training_performed=False,test_metrics_computed=mode=='test',registry_sha256=sha(REG/'verified_registry_v2.json'),report_path=str(OUT))
    if mode=='replay':
        pd.DataFrame(checks).to_csv(OUT/'replay_checks.csv',index=False); summary['max_replay_difference']=max(x['max_diff'] for x in checks)
        text=json.dumps(summary,indent=2)+'\n\n'+pd.DataFrame(checks).to_string(index=False)
    else:
        rows=[]
        for (name,ev),g in d.groupby(['model','evaluation_set']):
            for region,k in [('all',g),*list(g.groupby('region'))]:
                y=k.actual.to_numpy(); e=k.prediction.to_numpy()-y; z=np.abs(y)>1e-12; s=np.sum((y-y.mean())**2)
                a=dict(model=name,evaluation_set=ev,region=region,samples=len(y),MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),R2=1-np.sum(e**2)/s if s else np.nan,MAPE=100*np.mean(np.abs(e[z]/y[z])) if z.any() else np.nan,WAPE=100*np.abs(e).sum()/np.abs(y).sum(),bias=e.mean())
                if name.startswith('TFT_'):
                    q=k[['p10','p50','p90']].to_numpy(); delta=y[:,None]-q; a.update(coverage=np.mean((y>=q[:,0])&(y<=q[:,2])),interval_width=np.mean(q[:,2]-q[:,0]),crossings=int(np.sum((q[:,0]>q[:,1])|(q[:,1]>q[:,2]))),pinball=np.maximum(np.array([.1,.5,.9])*delta,(np.array([.1,.5,.9])-1)*delta).mean())
                rows.append(a)
        metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'test_metrics.csv',index=False); d.to_csv(OUT/'test_predictions.csv',index=False,encoding='utf-8-sig'); text=json.dumps(summary,indent=2)+'\n\n'+metrics[metrics.region.eq('all')].sort_values(['evaluation_set','MAE']).to_string(index=False)+'\n\nTFT FULL REGIONAL\n'+metrics[metrics.model.eq('TFT_Full')].to_string(index=False)
    save(OUT/'summary.json',summary); text+='\n\nSTATUS: V2 '+mode.upper()+' COMPLETE\n'; (OUT/'REPORT_TO_CHATGPT.txt').write_text(text,encoding='utf-8'); print(text)
try: main()
except Exception:
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
finally: shutil.copyfile(OUT/'REPORT_TO_CHATGPT.txt',REPORT)
