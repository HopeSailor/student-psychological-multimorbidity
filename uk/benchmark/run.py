"""Same-input, same-target benchmark. Run with two independent fold workers."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib,json,time,warnings
import joblib
import numpy as np
import pandas as pd
import sklearn,scipy,catboost,xgboost
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from models import Features,RiskModel,Calibrator,grids
from prepare import OUTCOMES
from metrics import review,classification,cutoffs
from thresholds import review_cut

HERE=Path(__file__).parent;PARENT=HERE.parent
INPUTS=['3','6','9','38_items','38_totals']


def ece(y,p):
    bins=np.minimum((p*10).astype(int),9)
    return float(sum(np.sum(bins==k)/len(y)*abs(y[bins==k].mean()-p[bins==k].mean())
                     for k in range(10) if np.any(bins==k)))


def rank_metrics(y,s,prob):
    a=y.max(1)
    return {'any_auroc':roc_auc_score(a,s),'any_auprc':average_precision_score(a,s),
            'any_high_sens_pauc':roc_auc_score(1-a,-s,max_fpr=.1),
            'raw_brier':brier_score_loss(a,s),'calibrated_brier':brier_score_loss(a,prob),
            'raw_ece10':ece(a,s),'calibrated_ece10':ece(a,prob)}


def decision_metrics(y,flag):
    a=y.max(1).astype(bool);tp=int((a&flag).sum());tn=int((~a&~flag).sum())
    return {**review(y,flag),'review_ppv':tp/flag.sum() if flag.any() else np.nan,
            'review_specificity':tn/(~a).sum(),'review_npv':tn/(~flag).sum() if (~flag).any() else np.nan}


def select_value(y,s):
    a=y.max(1)
    return (roc_auc_score(1-a,-s,max_fpr=.1),roc_auc_score(a,s))


def fit_fold(r,f):
    target=HERE/'outputs'/f'r{r}_f{f}';target.mkdir(exist_ok=False);(target/'models_restricted').mkdir()
    data=pd.read_csv(PARENT/'data/uk_items_restricted.csv').set_index('source_index')
    splits=pd.read_csv(PARENT/'outputs/splits_restricted.csv')
    part=splits[(splits['repeat']==r)&(splits.fold==f)]
    ix={role:g.source_index.to_numpy() for role,g in part.groupby('role')}
    roles=['inner_fit','inner_validation','fit','calibration','test']
    yi,yv,yf,yc,yt=[data.loc[ix[k],OUTCOMES].to_numpy(int) for k in roles]
    preds=[];cals=[];search=[];features=[];ranks=[];decisions=[];labels=[];optim=[];started=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for mode in INPUTS:
            fs=Features(mode).fit(data.loc[ix['inner_fit']],yi)
            ff=Features(mode).fit(data.loc[ix['fit']],yf)
            xi,xv=[fs.transform(data.loc[ix[k]]) for k in roles[:2]]
            xf,xc,xt=[ff.transform(data.loc[ix[k]]) for k in roles[2:]]
            count=38 if mode.startswith('38') else int(mode)
            for stage,selector in [('inner_fit',fs),('fit',ff)]:
                features.append({'input_set':mode,'stage':stage,'columns':json.dumps(selector.columns),'question_count':count})
            for name,grid in grids().items():
                keys={'repeat':r,'fold':f,'input_set':mode,'question_count':count,'model':name};scores=[]
                for cfg in grid:
                    m=RiskModel(name,cfg).fit(xi,yi);sv,_,_=m.predict(xv);value=select_value(yv,sv);scores.append(value)
                    search.append({**keys,'config':json.dumps(cfg),'inner_pauc':value[0],'inner_auroc':value[1]})
                    if hasattr(getattr(m,'model',None),'statuses'):
                        optim.append({**keys,'stage':'inner','config':cfg,'attempts':m.model.statuses})
                best=grid[max(range(len(grid)),key=lambda j:scores[j])]
                m=RiskModel(name,best).fit(xf,yf);sc,pc,_=m.predict(xc);st,pt,_=m.predict(xt)
                assert np.isfinite(sc).all() and np.isfinite(st).all() and np.all((st>=0)&(st<=1))
                calibration=Calibrator().fit(sc,yc.max(1));prob=calibration.predict(st)
                thresholds={'cal95':review_cut(yc,sc,.05),'cal99':review_cut(yc,sc,.01)}
                label_cut=cutoffs(yc,pc,.05) if pc is not None else None
                ranks.append({**keys,**rank_metrics(yt,st,prob)})
                for policy,threshold in thresholds.items():
                    decisions.append({**keys,'policy':policy,**decision_metrics(yt,st>=threshold)})
                for percent in [10,20,30,40,50,60,70,80,90]:
                    flag=np.zeros(len(st),bool);flag[np.argsort(-st,kind='stable')[:int(np.ceil(percent*len(st)/100))]]=True
                    decisions.append({**keys,'policy':f'capacity{percent}',**decision_metrics(yt,flag)})
                if pt is not None:
                    labels.append({**keys,**classification(yt,pt,pt>=label_cut)})
                for j,index in enumerate(ix['test']):
                    preds.append({**keys,'source_index':int(index),'score':float(st[j]),'probability':float(prob[j]),
                        **thresholds,**{f'y_{t}':int(yt[j,t]) for t in range(3)},
                        **{f'p_{t}':float(pt[j,t]) if pt is not None else np.nan for t in range(3)},
                        **{f'label_cut_{t}':float(label_cut[t]) if label_cut is not None else np.nan for t in range(3)}})
                for j,index in enumerate(ix['calibration']):
                    cals.append({**keys,'source_index':int(index),'score':float(sc[j]),
                                 **{f'y_{t}':int(yc[j,t]) for t in range(3)}})
                joblib.dump({'features':ff,'model':m,'calibrator':calibration,'thresholds':thresholds,
                             'label_cut':label_cut,'config':best},target/'models_restricted'/f'{mode}_{name}.joblib')
                if hasattr(getattr(m,'model',None),'statuses'):
                    optim.append({**keys,'stage':'fit','config':best,'attempts':m.model.statuses})
            for filename,rows in [('predictions_restricted.csv',preds),('calibration_restricted.csv',cals),
                                  ('search.csv',search),('features.csv',features),('ranking.csv',ranks),
                                  ('decisions.csv',decisions),('labels.csv',labels)]:
                pd.DataFrame(rows).to_csv(target/filename,index=False)
            print(f'repeat={r} fold={f} input={mode}: {len(grids())} models complete, elapsed={time.monotonic()-started:.0f}s',flush=True)
        warning_text=sorted(set(str(w.message) for w in caught))
    (target/'optimization.json').write_text(json.dumps(optim))
    (target/'complete.json').write_text(json.dumps({'models':len(INPUTS)*len(grids()),'warnings':warning_text,'elapsed_seconds':time.monotonic()-started},indent=2))
    return r,f


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    out=HERE/'outputs';out.mkdir(exist_ok=False)
    files=[HERE/'models.py',HERE/'run.py',HERE/'design.json',PARENT/'selection.py',PARENT/'network.py',PARENT/'joint.py',PARENT/'metrics.py',PARENT/'thresholds.py']
    meta={'code_hashes':{str(p.relative_to(PARENT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          'data_sha256':hashlib.sha256((PARENT/'data/uk_items_restricted.csv').read_bytes()).hexdigest(),
          'splits_sha256':hashlib.sha256((PARENT/'outputs/splits_restricted.csv').read_bytes()).hexdigest(),
          'versions':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'catboost':catboost.__version__,'xgboost':xgboost.__version__},
          'grids':grids(),'expected_final_models':15*len(INPUTS)*len(grids())}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[pool.submit(fit_fold,r,f) for r in range(3) for f in range(5)]
        for task in as_completed(tasks):print('Completed fold',task.result(),flush=True)
    (out/'complete.json').write_text(json.dumps({'completed_folds':15,'final_models':meta['expected_final_models']},indent=2))


if __name__=='__main__':main()
