from pathlib import Path
import json, hashlib, copy, os, sys, traceback
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/integrated_v2/20261223_090518_398605'
FREEZE=ROOT/'reports/phase15e/20261223_115621_296551'
REG=ROOT/'reports/phase16a/20261223_115729_207228'
TEST=ROOT/'reports/phase16b/20261223_120249_668832'
Q=['p10','p50','p90']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
class CropYieldInferenceV2:
    def __init__(self):
        self.protected={}
        for name in ['model_file_inventory.json','dataset_file_inventory.json']:
            for a in read(FREEZE/name): self.protected[(ROOT/a['file']).resolve()]=a['sha256']
        rp=REG/'verified_registry_v2.json'
        require(sha(rp)=='215bd32966c560831ba4d0f59d7d2c8f5855d000ffd6b1036c3857218e332668','Registry hash mismatch')
        r=next(x for x in read(rp) if x['phase']=='phase14c'); p=Path(r['registry_file']); self.folder=p.parent
        require(sha(p)==r['registry_sha256'] and read(p)==r['registry'],'Registry mismatch')
        for a in read(p.parent/'output_manifest.json'): self.protected[Path(a['file']).resolve()]=a['sha256']
        self.verify()
        schema=read(DATA/'feature_schema_v2_candidate.json'); self.target=schema['target']; self.nums=schema['numeric_features']; self.cats=schema['categorical_features']; self.soil=[c for c in self.nums if c.startswith('soil_')]; self.dynamic=[c for c in self.nums if c not in self.soil]
        self.panel=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','series_id']+self.nums+self.cats).set_index('sample_id'); require(self.panel.index.is_unique,'Duplicate sample ID')
        self.windows=pd.concat([pd.read_csv(DATA/f'temporal_{s}_manifest_candidate.csv') for s in ['validation','test']],ignore_index=True)
        require(len(self.windows)==236 and self.windows.target_sample_id.is_unique,'Window cohort mismatch')
        self.models=[]; torch.set_num_threads(2)
        pp=Path(read(self.folder/'summary.json')['model_path'])/'dataset_parameters.pt'
        require(pp.resolve() in self.protected,'Unverified parameters')
        self.params=torch.load(pp,map_location='cpu',weights_only=False)
        entries=sorted(r['registry'],key=lambda x:x['seed']); require([a['seed'] for a in entries]==[42,43,44],'Unexpected seeds')
        old=os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'); os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
        try:
            for a in entries:
                require(Path(a['checkpoint']).resolve() in self.protected,'Unverified checkpoint')
                model=TemporalFusionTransformer.load_from_checkpoint(a['checkpoint'],map_location='cpu'); model.eval(); model.requires_grad_(False)
                require(sum(v.numel() for v in model.parameters())==a['parameters'] and self.target not in model.hparams.x_reals,'Architecture mismatch')
                self.models.append((a['seed'],model))
        finally:
            if old is None: os.environ.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD',None)
            else: os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']=old
    def verify(self):
        for p,h in self.protected.items(): require(sha(p)==h,f'Hash mismatch: {p}')
    def options(self):
        cols=['region','province','season','target_year']; selections=self.windows[cols].rename(columns={'target_year':'year'}).sort_values(cols[:3]+['year'])
        return {'regions':sorted(self.windows.region.unique()),'provinces':sorted(self.windows.province.unique()),'years':sorted(map(int,self.windows.target_year.unique())), 'available_selections':json.loads(selections.to_json(orient='records',force_ascii=False)), 'mode':'retrospective_replay','forecast_horizon_reference_days':30,'model_version':'V2'}
    def _predict(self,w,placeholder=0.):
        require(len(w)>0,'Empty selection'); seq=[]
        for row in w.itertuples(index=False):
            x=self.panel.loc[[row.encoder_t3_sample_id,row.encoder_t2_sample_id,row.encoder_t1_sample_id,row.target_sample_id]].copy()
            require(x.year.tolist()==list(range(row.target_year-3,row.target_year+1)) and x.series_id.eq(row.series_id).all(),'Invalid window')
            require(np.isfinite(x[self.nums].to_numpy(float)).all(),'Invalid numeric features')
            x[self.target]=float(placeholder); x['window_id']=str(row.target_sample_id); x['step']=np.arange(4); seq.append(x.reset_index(drop=True))
        frame=pd.concat(seq,ignore_index=True); params=copy.deepcopy(self.params); enc=params['categorical_encoders']['__group_id__window_id']; old=dict(enc.classes_); enc.fit(frame.window_id,overwrite=False); require(all(enc.classes_[k]==v for k,v in old.items()),'Index encoder changed')
        ds=TimeSeriesDataSet.from_parameters(params,frame,predict=True,stop_randomization=True); require(len(ds)==len(w) and self.target not in ds.reals and 'window_id' not in ds.categoricals,'Invalid dataset')
        dl=ds.to_dataloader(train=False,batch_size=32,num_workers=0); pp=[]
        for seed,model in self.models:
            result=model.predict(dl,mode='quantiles',return_index=True,trainer_kwargs={'accelerator':'cpu','devices':1,'logger':False,'enable_progress_bar':False}); q=pd.DataFrame(result.output.detach().cpu().numpy().reshape(-1,3),index=result.index.window_id.astype(str)); require(q.index.is_unique and set(q.index)==set(w.target_sample_id),'Prediction ordering mismatch'); pp.append(q.loc[w.target_sample_id].to_numpy())
        values=np.mean(pp,axis=0); require(np.isfinite(values).all(),'Nonfinite prediction'); out=w[['target_sample_id','region','province','season','target_year','split']].rename(columns={'target_sample_id':'sample_id','target_year':'year'}).copy(); out[Q]=values
        return out,pp
    def predict_all(self): return self._predict(self.windows)[0]
    def predict(self,region,province,season,year,placeholder=0.):
        if type(year) is not int: raise ValueError('Year must be integer')
        w=self.windows.loc[self.windows.region.eq(region)&self.windows.province.eq(province)&self.windows.season.eq(season)&self.windows.target_year.eq(year)]
        if len(w)!=1: raise ValueError('Unsupported region/province/season/year combination')
        out,pp=self._predict(w,placeholder); r=json.loads(out.to_json(orient='records',force_ascii=False,double_precision=15))[0]; current=self.panel.loc[r['sample_id']]; r.update(model='TFT_Full',model_version='V2',ensemble_size=3,prediction_mode='retrospective_replay',forecast_horizon_reference_days=30,history_years=list(range(year-3,year)),unit='ton/ha',actual_yield_used_as_input=False,raw_quantiles_preserved=True,quantile_crossing=not r['p10']<=r['p50']<=r['p90'],inverted_interval=r['p10']>r['p90'],weather_features={k:float(current[k]) for k in self.dynamic if k not in ['year','area_lag2_ha']},soil_features={k:float(current[k]) for k in self.soil},area_lag2_ha=float(current['area_lag2_ha']),seed_predictions=[dict(seed=seed,**dict(zip(Q,map(float,v[0])))) for (seed,_),v in zip(self.models,pp)],soil_conditional_review=bool(w.iloc[0]['soil_conditional_review']),coverage_test=0.605634,limitations=['Retrospective replay only; publication vintage unverified','Mekong area unit metadata not independently verified','Combined season cutoff follows final harvest reference; not early forecast of both crops','Can Tho soil quality conditional'])
        return r

def audit(out):
    e=CropYieldInferenceV2(); live=e.predict_all(); refs=[]
    for p in [e.folder/'validation_predictions.csv',TEST/'test_predictions.csv']:
        d=pd.read_csv(p)
        if 'model' in d: d=d[d.model.eq('TFT_Full')]
        if 'evaluation_set' in d: d=d[d.evaluation_set.eq('matched')]
        refs.append(d[['sample_id']+Q])
    ref=pd.concat(refs); require(len(ref)==236 and ref.sample_id.is_unique,'Reference mismatch'); j=live.merge(ref,on='sample_id',validate='one_to_one',suffixes=('_live','_saved')); require(len(j)==236,'Cohort mismatch'); diff=max(float((j[k+'_live']-j[k+'_saved']).abs().max()) for k in Q); require(diff<=1e-5,f'Replay mismatch {diff}')
    examples=[]; perturb=0.; single=0.
    for _,g in live.groupby(['region','split']):
        a=g.iloc[0]; args=(a.region,a.province,a.season,int(a.year)); r=e.predict(*args); z=e.predict(*args,placeholder=10.); single=max(single,max(abs(r[k]-a[k]) for k in Q)); perturb=max(perturb,max(abs(r[k]-z[k]) for k in Q)); examples.append(r)
    require(max(single,perturb)<=1e-5,'Single/placeholder mismatch'); e.verify(); j.to_csv(out/'reproduction.csv',index=False); (out/'examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8'); return dict(phase='17A2_V2_INFERENCE',complete=True,checkpoints=3,validation=94,test=142,max_replay_difference=diff,max_single_difference=single,placeholder_difference=perturb,examples=len(examples),protected_files=len(e.protected),training_performed=False,report_path=str(out))
if __name__=='__main__':
    out=ROOT/'reports/phase17a2'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        s=audit(out); text=json.dumps(s,indent=2)+'\nSTATUS: PHASE 17A2 COMPLETE\n'; (out/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    except Exception:
        text=traceback.format_exc(); raise
    finally:
        (out/'REPORT_TO_CHATGPT.txt').write_text(text,encoding='utf-8'); (ROOT/'reports/REPORT_TO_CHATGPT.txt').write_text(text,encoding='utf-8'); print(text)
