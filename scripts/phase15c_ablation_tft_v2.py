from pathlib import Path
from datetime import datetime
import json, hashlib, shutil, traceback, sys
import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data.encoders import TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/integrated_v2/20261223_090518_398605'
VARIANT=sys.argv[1]
assert VARIANT in ['No_Weather','No_Soil','No_Cultivation']
RUN=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+VARIANT
OUT=ROOT/'reports/phase15c'/RUN
MODELS=ROOT/'models/v2/phase15c'/RUN
OUT.mkdir(parents=True); MODELS.mkdir(parents=True)
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2)
    protected={}
    for phase,run in [('13a','20261223_090518_398605'),('14a','20261223_091310_097299'),('14b','20261223_091624_225158'),('14c','20261223_091917_308139'),('15b','20261223_095954_537172')]:
        for item in json.loads((ROOT/'reports'/('phase'+phase)/run/'output_manifest.json').read_text(encoding='utf-8-sig')):
            p=Path(item['file']); assert sha(p)==item['sha256'],p; protected[p]=item['sha256']
    schema=json.loads((DATA/'feature_schema_v2_candidate.json').read_text(encoding='utf-8-sig'))
    num=schema['numeric_features']; cat=schema['categorical_features']; target=schema['target']
    static=[c for c in num if c.startswith('soil_')]; dynamic=[c for c in num if c not in static]
    assert len(static)==6 and len(dynamic)==18
    if VARIANT=='No_Weather': dynamic=['year','area_lag2_ha']
    elif VARIANT=='No_Soil': static=[]
    else: dynamic.remove('area_lag2_ha')
    num=static+dynamic
    print('ABLATION:',VARIANT,'static:',static,'dynamic:',dynamic,flush=True)
    panel=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','series_id']+num+cat+[target]); panel=panel[panel.year<=2021].set_index('sample_id')
    # Each manifest window becomes an independent four-step sequence. Group IDs are indexing only, never model inputs.
    def build(split):
        w=pd.read_csv(DATA/f'temporal_{split}_manifest_candidate.csv'); frames=[]; truth=[]
        for r in w.itertuples(index=False):
            ids=[r.encoder_t3_sample_id,r.encoder_t2_sample_id,r.encoder_t1_sample_id,r.target_sample_id]
            x=panel.loc[ids].copy(); assert x.series_id.nunique()==1 and list(x.year)==list(range(r.target_year-3,r.target_year+1))
            y=float(x[target].iloc[-1]); assert np.isfinite(y)
            x[target]=[0.,0.,0.,y]; x['window_id']=str(r.target_sample_id); x['step']=np.arange(4); frames.append(x.reset_index(drop=True)); truth.append(dict(sample_id=r.target_sample_id,region=r.region,province=r.province,season=r.season,year=r.target_year,actual=y))
        return pd.concat(frames,ignore_index=True),pd.DataFrame(truth)
    tr,yt=build('train'); va,yv=build('validation'); assert len(yt)==641 and len(yv)==94
    # Fit target scaling on actual training labels only; encoder dummy targets are excluded from features.
    norm=TorchNormalizer(method='standard'); norm.fit(torch.tensor(yt.actual.to_numpy(),dtype=torch.float32))
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    # Pre-register validation window identifiers for indexing only, without fitting any feature scaler on validation.
    enc=NaNLabelEncoder().fit(pd.concat([tr.window_id,va.window_id],ignore_index=True))
    ds=TimeSeriesDataSet(tr,time_idx='step',target=target,group_ids=['window_id'],min_encoder_length=3,max_encoder_length=3,min_prediction_length=1,max_prediction_length=1,static_categoricals=cat,static_reals=static,time_varying_known_reals=dynamic,time_varying_unknown_reals=[],target_normalizer=norm,categorical_encoders={'__group_id__window_id':enc},add_relative_time_idx=False,add_target_scales=False,add_encoder_length=False)
    vd=TimeSeriesDataSet.from_dataset(ds,va,predict=True,stop_randomization=True)
    assert len(ds)==641 and len(vd)==94 and target not in ds.reals and 'window_id' not in ds.categoricals
    torch.save(ds.get_parameters(),MODELS/'dataset_parameters.pt')
    tl=ds.to_dataloader(train=True,batch_size=32,num_workers=0); vl=vd.to_dataloader(train=False,batch_size=32,num_workers=0)
    quantiles=[.1,.5,.9]; preds=[]; seeds=[]
    def metric(y,p):
        return dict(MAE=float(mean_absolute_error(y,p[:,1])),RMSE=float(np.sqrt(mean_squared_error(y,p[:,1]))),R2=float(r2_score(y,p[:,1])),coverage=float(np.mean((y>=p[:,0])&(y<=p[:,2]))),interval_width=float(np.mean(p[:,2]-p[:,0])),crossings=int(np.sum((p[:,0]>p[:,1])|(p[:,1]>p[:,2]))),pinball=float(np.maximum(np.asarray(quantiles)*(y[:,None]-p),(np.asarray(quantiles)-1)*(y[:,None]-p)).mean()))
    for seed in [42,43,44]:
        print(f'{VARIANT}: training seed {seed} (max 200 epochs)',flush=True)
        pl.seed_everything(seed,workers=True)
        ck=ModelCheckpoint(dirpath=MODELS/f'seed{seed}',monitor='val_loss',mode='min',save_top_k=1,filename='best')
        model=TemporalFusionTransformer.from_dataset(ds,learning_rate=.001,hidden_size=16,attention_head_size=4,hidden_continuous_size=8,dropout=.1,loss=QuantileLoss(quantiles=quantiles),output_size=3,log_interval=-1,reduce_on_plateau_patience=8)
        trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=200,gradient_clip_val=.1,callbacks=[ck,EarlyStopping(monitor='val_loss',patience=25,mode='min')],logger=False,enable_model_summary=False,deterministic=True)
        trainer.fit(model,tl,vl)
        model=TemporalFusionTransformer.load_from_checkpoint(ck.best_model_path,map_location='cpu'); model.eval()
        result=model.predict(vl,mode='quantiles',return_index=True,trainer_kwargs={'accelerator':'cpu','devices':1,'logger':False,'enable_progress_bar':False})
        p=result.output.detach().cpu().numpy().reshape(-1,3); idx=result.index.window_id.astype(str)
        aligned=pd.DataFrame(p,columns=['p10','p50','p90']); aligned['sample_id']=idx.to_numpy(); aligned=yv[['sample_id']].merge(aligned,on='sample_id',validate='one_to_one'); p=aligned[['p10','p50','p90']].to_numpy(); assert p.shape==(94,3) and np.isfinite(p).all()
        preds.append(p); seeds.append(dict(seed=seed,checkpoint=ck.best_model_path,parameters=sum(v.numel() for v in model.parameters()),**metric(yv.actual.to_numpy(),p)))
        print(seeds[-1],flush=True)
    p=np.mean(preds,axis=0); result=yv.copy(); result[['p10','p50','p90']]=p; result.to_csv(OUT/'validation_predictions.csv',index=False,encoding='utf-8-sig')
    rows=[dict(region='all',samples=len(yv),**metric(yv.actual.to_numpy(),p))]
    for region in yv.region.unique():
        m=yv.region.eq(region).to_numpy(); rows.append(dict(region=region,samples=int(m.sum()),**metric(yv.actual.to_numpy()[m],p[m])))
    pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False); pd.DataFrame(seeds).to_csv(OUT/'seed_metrics.csv',index=False); save(OUT/'model_registry.json',seeds)
    for path,h in protected.items(): assert sha(path)==h,path
    summary=dict(variant=VARIANT,static_features=static,dynamic_features=dynamic,phase='15C_V2_ABLATION',train_samples=641,validation_samples=94,runs=3,encoder_length=3,decoder_length=1,quantiles=quantiles,target_history_used=False,validation_group_ids_registered_for_indexing_only=True,test_metrics_computed=False,protected_files_verified=len(protected),complete=True,model_path=str(MODELS),report_path=str(OUT))
    save(OUT/'summary.json',summary)
    report=json.dumps(summary,indent=2)+'\n\nVALIDATION METRICS\n'+pd.DataFrame(rows).to_string(index=False)+'\n\nSEED METRICS\n'+pd.DataFrame(seeds).drop(columns='checkpoint').to_string(index=False)
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(report,encoding='utf-8'); save(OUT/'output_manifest.json',[dict(file=str(f),bytes=f.stat().st_size,sha256=sha(f)) for folder in [OUT,MODELS] for f in folder.rglob('*') if f.is_file()]); print(report); print('STATUS: V2 TFT ABLATION COMPLETE')
try: main()
except Exception:
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
finally: shutil.copyfile(OUT/'REPORT_TO_CHATGPT.txt',ROOT/'reports/REPORT_TO_CHATGPT.txt')
