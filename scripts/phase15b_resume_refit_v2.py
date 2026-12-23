from pathlib import Path
from datetime import datetime
import json, hashlib, shutil, traceback, os
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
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
RUN=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
OUT=ROOT/'reports/phase15b'/RUN
MODELS=ROOT/'models/v2/phase15b'/RUN
OUT.mkdir(parents=True); MODELS.mkdir(parents=True)
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2)
    protected={}
    for phase,run in [('13a','20261223_090518_398605'),('14a','20261223_091310_097299'),('14b','20261223_091624_225158'),('14c','20261223_091917_308139')]:
        for item in json.loads((ROOT/'reports'/('phase'+phase)/run/'output_manifest.json').read_text(encoding='utf-8-sig')):
            p=Path(item['file']); assert sha(p)==item['sha256'],p; protected[p]=item['sha256']
    schema=json.loads((DATA/'feature_schema_v2_candidate.json').read_text(encoding='utf-8-sig'))
    num=schema['numeric_features']; cat=schema['categorical_features']; target=schema['target']
    static=[c for c in num if c.startswith('soil_')]; dynamic=[c for c in num if c not in static]
    assert len(static)==6 and len(dynamic)==18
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
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    quantiles=[.1,.5,.9]
    def metric(y,p):
        return dict(MAE=float(mean_absolute_error(y,p[:,1])),RMSE=float(np.sqrt(mean_squared_error(y,p[:,1]))),R2=float(r2_score(y,p[:,1])),coverage=float(np.mean((y>=p[:,0])&(y<=p[:,2]))),interval_width=float(np.mean(p[:,2]-p[:,0])),crossings=int(np.sum((p[:,0]>p[:,1])|(p[:,1]>p[:,2]))),pinball=float(np.maximum(np.asarray(quantiles)*(y[:,None]-p),(np.asarray(quantiles)-1)*(y[:,None]-p)).mean()))
    def datasets(a,ya,b,yb):
        norm=TorchNormalizer(method='standard')
        norm.fit(torch.tensor(ya.actual.to_numpy(),dtype=torch.float32))
        enc=NaNLabelEncoder().fit(pd.concat([a.window_id,b.window_id],ignore_index=True))
        ds=TimeSeriesDataSet(a,time_idx='step',target=target,group_ids=['window_id'],min_encoder_length=3,max_encoder_length=3,min_prediction_length=1,max_prediction_length=1,static_categoricals=cat,static_reals=static,time_varying_known_reals=dynamic,time_varying_unknown_reals=[],target_normalizer=norm,categorical_encoders={'__group_id__window_id':enc},add_relative_time_idx=False,add_target_scales=False,add_encoder_length=False)
        vd=TimeSeriesDataSet.from_dataset(ds,b,predict=True,stop_randomization=True)
        assert len(ds)==len(ya) and len(vd)==len(yb) and target not in ds.reals and 'window_id' not in ds.categoricals
        return ds,vd
    configs={'Base':dict(hidden_size=16,hidden_continuous_size=8,attention_head_size=4,dropout=.1),'Regularized':dict(hidden_size=16,hidden_continuous_size=8,attention_head_size=4,dropout=.25),'Compact':dict(hidden_size=8,hidden_continuous_size=4,attention_head_size=2,dropout=.15)}
    def fit(ds,vd,truth,name,seed,config,epochs=None):
        pl.seed_everything(seed,workers=True)
        folder=MODELS/name/f'seed{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        tl=ds.to_dataloader(train=True,batch_size=32,num_workers=0)
        vl=vd.to_dataloader(train=False,batch_size=32,num_workers=0)
        model=TemporalFusionTransformer.from_dataset(ds,learning_rate=.001,**config,loss=QuantileLoss(quantiles=quantiles),output_size=3,log_interval=-1,reduce_on_plateau_patience=8)
        if epochs is None:
            ck=ModelCheckpoint(dirpath=folder,monitor='val_loss',mode='min',save_top_k=1,filename='best')
            callbacks=[ck,EarlyStopping(monitor='val_loss',patience=25,mode='min')]
            trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=200,gradient_clip_val=.1,callbacks=callbacks,logger=False,enable_model_summary=False,deterministic=True,enable_progress_bar=False)
            trainer.fit(model,tl,vl)
            path=ck.best_model_path
            best_epoch=int(torch.load(path,map_location='cpu',weights_only=False)['epoch'])+1
            model=TemporalFusionTransformer.load_from_checkpoint(path,map_location='cpu')
        else:
            # Fixed epoch refit: no outer validation supplied to fit or scheduler.
            model.hparams.reduce_on_plateau_patience=None
            original_configure = model.configure_optimizers
            def optimizer_only():
                result = original_configure()
                if isinstance(result, torch.optim.Optimizer):
                    return result
                if isinstance(result, dict):
                    return result['optimizer']
                if isinstance(result, (tuple, list)):
                    first = result[0]
                    if isinstance(first, (tuple, list)):
                        first = first[0]
                    if isinstance(first, dict):
                        first = first['optimizer']
                    assert isinstance(first, torch.optim.Optimizer)
                    return first
                raise TypeError(type(result))
            model.configure_optimizers = optimizer_only
            print(f'REFIT {name} seed={seed} epochs={epochs}', flush=True)
            trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,gradient_clip_val=.1,logger=False,enable_checkpointing=False,enable_model_summary=False,deterministic=True,enable_progress_bar=True,limit_val_batches=0)
            trainer.fit(model,tl)
            path=str(folder/'fixed.ckpt'); trainer.save_checkpoint(path)
            best_epoch=epochs
        model.eval()
        result=model.predict(vl,mode='quantiles',return_index=True,trainer_kwargs={'accelerator':'cpu','devices':1,'logger':False,'enable_progress_bar':False})
        aligned=pd.DataFrame(result.output.detach().cpu().numpy().reshape(-1,3),columns=['p10','p50','p90'])
        aligned['sample_id']=result.index.window_id.astype(str).to_numpy()
        p=truth[['sample_id']].merge(aligned,on='sample_id',validate='one_to_one')[['p10','p50','p90']].to_numpy()
        assert p.shape==(len(truth),3) and np.isfinite(p).all()
        row=dict(config=name,seed=seed,best_epoch=best_epoch,checkpoint=path,**metric(truth.actual.to_numpy(),p))
        print(row,flush=True)
        return p,row
    inner_train=yt[yt.year<=2017].copy()
    inner_val=yt[yt.year.between(2018,2019)].copy()
    assert len(inner_train)+len(inner_val)==len(yt)
    old_run='20261223_093219_527554'
    old_out=ROOT/'reports/phase15b'/old_run
    old_models=ROOT/'models/v2/phase15b'/old_run
    rows=pd.read_csv(old_out/'inner_seed_metrics.csv')
    rank=pd.read_csv(old_out/'inner_ranking.csv').sort_values('MAE')
    selection=json.loads((old_out/'selection.json').read_text(encoding='utf-8-sig'))
    assert len(rows)==9 and set(zip(rows.config,rows.seed))=={(c,k) for c in configs for k in [42,43,44]}
    assert len(rank)==3 and set(rank.config)==set(configs) and np.isfinite(rank.MAE).all()
    winner=str(rank.iloc[0].config)
    epochs=int(np.median(rows.loc[rows.config==winner,'best_epoch']))
    assert winner==selection['config'] and epochs==selection['fixed_refit_epochs'] and selection['parameters']==configs[winner]
    assert 1<=epochs<=200
    for name in ['inner_seed_metrics.csv','inner_ranking.csv','selection.json']:
        source=old_out/name
        protected[source]=sha(source)
        shutil.copy2(source,OUT/name)
    for r in rows.itertuples(index=False):
        source=Path(r.checkpoint)
        assert source.is_file() and source.resolve().is_relative_to(old_models.resolve()),source
        protected[source]=sha(source)
        destination=MODELS/r.config/f'seed{r.seed}'/source.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        assert sha(destination)==protected[source]
        rows.loc[(rows.config==r.config)&(rows.seed==r.seed),'checkpoint']=str(destination)
    rows.to_csv(OUT/'inner_seed_metrics.csv',index=False)
    source=old_models/'inner_dataset_parameters.pt'
    protected[source]=sha(source)
    shutil.copy2(source,MODELS/source.name)
    print('RECOVERED 9 INNER RUNS:',winner,'fixed epochs:',epochs,flush=True)
    ds,vd=datasets(tr,yt,va,yv)
    torch.save(ds.get_parameters(),MODELS/'dataset_parameters.pt')
    preds=[]; seeds=[]
    for seed in [42,43,44]:
        p,row=fit(ds,vd,yv,'Refit_'+winner,seed,configs[winner],epochs); preds.append(p); seeds.append(row)
    p=np.mean(preds,axis=0); result=yv.copy(); result[['p10','p50','p90']]=p
    result.to_csv(OUT/'validation_predictions.csv',index=False,encoding='utf-8-sig')
    metrics=[dict(region='all',samples=len(yv),**metric(yv.actual.to_numpy(),p))]
    for region in yv.region.unique():
        m=yv.region.eq(region).to_numpy(); metrics.append(dict(region=region,samples=int(m.sum()),**metric(yv.actual.to_numpy()[m],p[m])))
    pd.DataFrame(metrics).to_csv(OUT/'validation_metrics.csv',index=False)
    save(OUT/'model_registry.json',seeds)
    for path,h in protected.items(): assert sha(path)==h,path
    summary=dict(phase='15B_V2_TFT_TUNING',inner_train_samples=len(inner_train),inner_validation_samples=len(inner_val),outer_train_samples=len(yt),outer_validation_samples=len(yv),winner=winner,fixed_refit_epochs=epochs,runs=12,recovered_inner_runs=9,new_refit_runs=3,source_tuning_run=old_run,refit_scheduler_disabled=True,target_history_used=False,test_metrics_computed=False,protected_files_verified=len(protected),complete=True,model_path=str(MODELS),report_path=str(OUT))
    save(OUT/'summary.json',summary)
    report=json.dumps(summary,indent=2)+'\\n\\nINNER RANKING\\n'+rank.to_string(index=False)+'\\n\\nOUTER VALIDATION\\n'+pd.DataFrame(metrics).to_string(index=False)
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(report,encoding='utf-8')
    save(OUT/'output_manifest.json',[dict(file=str(f),bytes=f.stat().st_size,sha256=sha(f)) for folder in [OUT,MODELS] for f in folder.rglob('*') if f.is_file()])
    print(report); print('STATUS: V2 TFT TUNING COMPLETE')
try: main()
except Exception:
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
finally: shutil.copyfile(OUT/'REPORT_TO_CHATGPT.txt',ROOT/'reports/REPORT_TO_CHATGPT.txt')
