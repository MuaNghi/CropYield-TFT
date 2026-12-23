from pathlib import Path
from datetime import datetime
import json, hashlib, shutil, traceback, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/integrated_v2/20261223_090518_398605'
RUN=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
OUT=ROOT/'reports/phase14b'/RUN
MODELS=ROOT/'models/v2/phase14b'/RUN
OUT.mkdir(parents=True); MODELS.mkdir(parents=True)
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
class Recurrent(nn.Module):
    def __init__(self,kind,d,s):
        super().__init__()
        self.rnn=getattr(nn,kind)(d,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+d+s,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,h,c,s):
        z,_=self.rnn(h)
        return self.head(torch.cat([z[:,-1],c,s],dim=1)).squeeze(-1)
def main():
    torch.set_num_threads(2)
    protected={}
    for phase,run in [('phase13a','20261223_090518_398605'),('phase14a','20261223_091310_097299')]:
        for item in read(ROOT/'reports'/phase/run/'output_manifest.json'):
            p=Path(item['file']); assert sha(p)==item['sha256'],p; protected[p]=item['sha256']
    schema=read(DATA/'feature_schema_v2_candidate.json'); target=schema['target']; cats=schema['categorical_features']; nums=schema['numeric_features']
    static=[c for c in nums if c.startswith('soil_')]; dyn=[c for c in nums if c not in static]
    panel=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','series_id']+nums+cats)
    panel=panel[panel.year<=2021].set_index('sample_id')
    def load(split):
        w=pd.read_csv(DATA/f'temporal_{split}_manifest_candidate.csv')
        t=pd.read_csv(DATA/f'tabular_{split}_candidate.csv').set_index('sample_id').loc[w.target_sample_id].reset_index()
        h=[]
        for lag in [3,2,1]:
            p=panel.loc[w[f'encoder_t{lag}_sample_id']]
            assert np.array_equal(p.year.to_numpy(),t.year.to_numpy()-lag)
            assert np.array_equal(p.series_id.to_numpy(),t.series_id.to_numpy())
            h.append(p[dyn].to_numpy(float))
        return t,np.stack(h,axis=1)
    tr,htr=load('train'); va,hva=load('validation'); assert len(tr)==641 and len(va)==94
    ml=pd.read_csv(ROOT/'reports/phase14a/20261223_091310_097299/validation_predictions.csv')
    assert set(va.sample_id)==set(ml.loc[ml.evaluation_set.eq('matched'),'sample_id'])
    ds=StandardScaler().fit(np.concatenate([htr.reshape(-1,len(dyn)),tr[dyn].to_numpy(float)]))
    ss=StandardScaler().fit(tr[static]); enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[cats]); ys=StandardScaler().fit(tr[[target]])
    def tensor(x):
        assert np.isfinite(x).all(); return torch.tensor(x,dtype=torch.float32)
    def transform(t,h):
        return (tensor(ds.transform(h.reshape(-1,len(dyn))).reshape(h.shape)),tensor(ds.transform(t[dyn].to_numpy(float))),tensor(np.concatenate([ss.transform(t[static]),enc.transform(t[cats])],axis=1)))
    a=transform(tr,htr); b=transform(va,hva); y=tensor(ys.transform(tr[[target]]).ravel())
    import joblib
    joblib.dump(dict(dynamic=dyn,static=static,categorical=cats,dynamic_scaler=ds,static_scaler=ss,encoder=enc,target_scaler=ys),MODELS/'preprocessing.joblib')
    records=[]; preds=[]; runs=[]; registry=[]
    def metric(t,p):
        z=t[target].to_numpy(); mask=np.abs(z)>1e-12
        return dict(samples=len(z),MAE=float(mean_absolute_error(z,p)),RMSE=float(np.sqrt(mean_squared_error(z,p))),R2=float(r2_score(z,p)),MAPE=float(np.mean(np.abs((z[mask]-p[mask])/z[mask]))*100),bias=float(np.mean(p-z)))
    for kind in ['LSTM','GRU']:
        pp=[]; artifacts=[]
        for seed in [42,43,44]:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model=Recurrent(kind,len(dyn),a[2].shape[1]); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            best=float('inf'); state=None; stale=0; best_epoch=0
            for epoch in range(1,201):
                model.train()
                for idx in torch.randperm(len(tr)).split(32):
                    opt.zero_grad(); loss=nn.functional.l1_loss(model(*(x[idx] for x in a)),y[idx]); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                model.eval()
                with torch.no_grad(): p=ys.inverse_transform(model(*b).numpy().reshape(-1,1)).ravel()
                score=mean_absolute_error(va[target],p)
                if score<best-1e-6:
                    best=score; best_epoch=epoch; state={k:v.detach().clone() for k,v in model.state_dict().items()}; stale=0
                else: stale+=1
                if stale>=25: break
            assert state is not None
            path=MODELS/f'{kind}_seed{seed}.pt'; torch.save(state,path)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model.eval()
            with torch.no_grad(): p=ys.inverse_transform(model(*b).numpy().reshape(-1,1)).ravel()
            assert abs(mean_absolute_error(va[target],p)-best)<1e-6
            pp.append(p); artifacts.append(dict(seed=seed,file=str(path),sha256=sha(path)))
            runs.append(dict(model=kind,seed=seed,best_epoch=best_epoch,epochs=epoch,**metric(va,p)))
            print(kind,seed,'best epoch',best_epoch,'MAE',best,flush=True)
        p=np.mean(pp,axis=0); records.append(dict(model=kind,region='all',**metric(va,p)))
        for region in va.region.unique():
            mask=va.region.eq(region); records.append(dict(model=kind,region=region,**metric(va.loc[mask],p[mask])))
        frame=va[['sample_id','region','province','season','year']].copy(); frame['model']=kind; frame['actual']=va[target]; frame['prediction']=p; preds.append(frame)
        registry.append(dict(model=kind,hidden_size=32,static_input_size=a[2].shape[1],dynamic_input_size=len(dyn),artifacts=artifacts))
    for p,h in protected.items(): assert sha(p)==h,p
    results=pd.DataFrame(records); results.to_csv(OUT/'validation_metrics.csv',index=False); pd.DataFrame(runs).to_csv(OUT/'seed_metrics.csv',index=False); pd.concat(preds).to_csv(OUT/'validation_predictions.csv',index=False); save(OUT/'model_registry_v2.json',registry)
    summary=dict(phase='14B_V2_RECURRENT',train_samples=len(tr),validation_samples=len(va),runs=len(runs),encoder_length=3,dynamic_features=len(dyn),static_numeric_features=len(static),categorical_features=len(cats),target_history_used=False,preprocessing_train_only=True,early_stopping_on_validation=True,test_metrics_computed=False,protected_files_verified=len(protected),complete=True,model_path=str(MODELS),report_path=str(OUT))
    save(OUT/'summary.json',summary)
    report=json.dumps(summary,indent=2)+'\n\nVALIDATION METRICS\n'+results.to_string(index=False)+'\n\nSEED METRICS\n'+pd.DataFrame(runs).to_string(index=False)
    (OUT/'REPORT_TO_CHATGPT.txt').write_text(report,encoding='utf-8'); save(OUT/'output_manifest.json',[dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size) for folder in [OUT,MODELS] for p in folder.iterdir() if p.is_file()]); print(report); print('STATUS: V2 RECURRENT COMPLETE')
if __name__=='__main__':
    try: main()
    except Exception:
        (OUT/'REPORT_TO_CHATGPT.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
    finally: shutil.copyfile(OUT/'REPORT_TO_CHATGPT.txt',ROOT/'reports/REPORT_TO_CHATGPT.txt')
