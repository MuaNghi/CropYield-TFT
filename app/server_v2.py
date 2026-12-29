"""Local dual-version API; preserves original V1 routes."""
import sys, json, argparse, threading
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import server as v1
from app.inference_v2 import CropYieldInferenceV2, DATA, TEST, sha


# PHASE19_CQR
CQR_Q = 0.08104840

CQR_RESEARCH = {
    "method": "CQR",
    "alpha": 0.2,
    "q": CQR_Q,
    "validation_samples": 94,
    "test_samples": 142,
    "original_covered": 86,
    "calibrated_covered": 107,
    "original_coverage": 86 / 142,
    "calibrated_coverage": 107 / 142,
    "original_mean_width": 0.620259,
    "calibrated_mean_width": 0.782356,
    "validation_original_coverage": 67 / 94,
    "validation_calibrated_coverage": 76 / 94,
    "regional_coverage": {
        "red_river_delta": {
            "original": 44 / 66,
            "calibrated": 54 / 66
        },
        "mekong_delta": {
            "original": 42 / 76,
            "calibrated": 53 / 76
        }
    },
    "p50_unchanged": True,
    "test_used_for_calibration": False,
    "exploratory_post_test": True,
    "future_coverage_guaranteed": False
}

def attach_cqr(result):
    lower = float(result["p10"]) - CQR_Q
    upper = float(result["p90"]) + CQR_Q

    comparison = result.get("historical_comparison")
    observed = comparison.get("actual_yield") if comparison else None

    result["cqr"] = {
        "method": "CQR",
        "alpha": 0.2,
        "q": CQR_Q,
        "lower": lower,
        "p50": float(result["p50"]),
        "upper": upper,
        "width": upper - lower,
        "inside_interval": (
            lower <= observed <= upper
            if observed is not None else None
        ),
        "original_coverage_test": 86 / 142,
        "coverage_test": 107 / 142,
        "calibration_source": "Validation 2020-2021",
        "exploratory_post_test": True,
        "future_coverage_guaranteed": False
    }
    return result

class Handler(v1.CropYieldHandler):
    def do_GET(self):
        u=urlsplit(self.path)
        if not u.path.startswith('/api/v2/'): return super().do_GET()
        try:
            if u.path=='/api/v2/health': result=dict(status='healthy',model='TFT_Full',model_version='V2',models_loaded=len(engine.models),mode='retrospective_replay',training_enabled=False)
            elif u.path=='/api/v2/options': result=engine.options()
            elif u.path=='/api/v2/research': result=dict(research,cqr=CQR_RESEARCH)
            elif u.path=='/api/v2/history':
                q=parse_qs(u.query); keys=['region','province','season']; selection={k:q.get(k,[''])[0] for k in keys}
                rows=actual.copy()
                for k,val in selection.items(): rows=rows[rows[k].eq(val)]
                if rows.empty: raise ValueError('Unsupported selection')
                result=dict(**selection,prediction_source='archived_research_predictions',records=json.loads(rows.merge(archived,on='sample_id',how='left',validate='one_to_one').sort_values('year').to_json(orient='records',force_ascii=False)))
            else: return self.send_json({'error':'Endpoint not found'},404)
            self.send_json(result)
        except ValueError as e: self.send_json({'error':str(e)},400)
        except Exception as e:
            print(repr(e),flush=True); self.send_json({'error':'Internal server error'},500)
    def do_POST(self):
        if urlsplit(self.path).path!='/api/v2/predict': return super().do_POST()
        try:
            if not self.headers.get('Content-Type','').startswith('application/json'): raise ValueError('JSON required')
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=4096: raise ValueError('Invalid body size')
            p=json.loads(self.rfile.read(n).decode('utf-8'))
            if not isinstance(p,dict) or set(p)!={'region','province','season','year'} or any(not isinstance(p[k],str) for k in ['region','province','season']) or type(p['year']) is not int: raise ValueError('Expected region, province, season, integer year only')
            with v1.MODEL_LOCK: r=engine.predict(**p)
            y=actual.set_index('sample_id').loc[r['sample_id'],'target_yield']
            if pd.notna(y):
                y=float(y); r['historical_comparison']=dict(actual_yield=y,signed_error=r['p50']-y,absolute_error=abs(r['p50']-y),inside_p10_p90=r['p10']<=y<=r['p90'],used_after_inference_only=True)
            else: r['historical_comparison']=None
            attach_cqr(r)
            self.send_json(r)
        except (ValueError,TypeError) as e: self.send_json({'error':str(e)},400)
        except Exception as e:
            print(repr(e),flush=True); self.send_json({'error':'Model inference failed'},500)

def main():
    global engine,actual,archived,research
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8766); args=parser.parse_args()
    engine=CropYieldInferenceV2()
    actual=pd.read_csv(DATA/'integrated_panel_candidate.csv',usecols=['sample_id','region','province','season','year','split','target_yield'])
    assert actual.sample_id.is_unique
    for name,h in [('test_predictions.csv','9983c98ea26c930c4c054d20dc383885a47663ed83fc0eb5ca1a80139e438bee'),('test_metrics.csv','5db43bc68e14186404925a5ac3206f249d63f881d92daa2ee9af25448b613f15')]:
        if sha(TEST/name)!=h: raise RuntimeError('Research file hash mismatch: '+name)
    a=pd.read_csv(TEST/'test_predictions.csv'); a=a[a.model.eq('TFT_Full') & a.evaluation_set.eq('matched')]
    b=pd.read_csv(engine.folder/'validation_predictions.csv'); b=b[b.model.eq('TFT_Full')] if 'model' in b else b
    if 'evaluation_set' in b: b=b[b.evaluation_set.eq('matched')]
    archived=pd.concat([b[['sample_id','p10','p50','p90']],a[['sample_id','p10','p50','p90']]],ignore_index=True)
    assert len(archived)==236 and archived.sample_id.is_unique
    metrics=pd.read_csv(TEST/'test_metrics.csv'); research=dict(model_version='V2',primary_model='TFT_Full',test_period='2022-2024',models=json.loads(metrics.to_json(orient='records')),mode='retrospective_replay',nominal_coverage=.8,observed_coverage=.605634)
    v1.ENGINE=v1.CropYieldInference(); v1.ACTUAL,v1.ARCHIVED,v1.RESEARCH=v1.load_reference_information()
    with v1.ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        print(f'DUAL API READY http://127.0.0.1:{args.port}',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
if __name__=='__main__': main()
