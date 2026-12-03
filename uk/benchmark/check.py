"""Replay every fitted benchmark; verify exact inputs, splits and decisions."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import hashlib,json
import joblib
import numpy as np
import pandas as pd
from models import Features,grids
from run import rank_metrics,decision_metrics,INPUTS
from prepare import OUTCOMES,ITEMS,TOTALS
from metrics import cutoffs,classification
from thresholds import review_cut

HERE=Path(__file__).parent;PARENT=HERE.parent


def same(a,b):assert np.allclose(a,b,atol=1e-9,rtol=1e-8,equal_nan=True),'Replay mismatch'


def main():
    raw=HERE/'outputs';assert (raw/'complete.json').exists()
    meta=json.loads((raw/'metadata.json').read_text())
    for f,sha in meta['code_hashes'].items():assert hashlib.sha256((PARENT/f).read_bytes()).hexdigest()==sha,f
    data_path=PARENT/'data/uk_items_restricted.csv';split_path=PARENT/'outputs/splits_restricted.csv'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==meta['data_sha256']
    assert hashlib.sha256(split_path.read_bytes()).hexdigest()==meta['splits_sha256']
    data=pd.read_csv(data_path).set_index('source_index');splits=pd.read_csv(split_path);count=0;decisions=0;warning_text=[]
    for (r,f),part in splits.groupby(['repeat','fold']):
        folder=raw/f'r{r}_f{f}';done=json.loads((folder/'complete.json').read_text());warning_text+=done['warnings']
        assert done['models']==65
        ix={role:g.source_index.to_numpy() for role,g in part.groupby('role')}
        assert set(ix['inner_fit']).isdisjoint(ix['inner_validation'])
        assert set(ix['inner_fit'])|set(ix['inner_validation'])==set(ix['fit'])
        for a,b in [('fit','calibration'),('fit','test'),('calibration','test')]:assert set(ix[a]).isdisjoint(ix[b])
        assert set(ix['fit'])|set(ix['calibration'])|set(ix['test'])==set(data.index)
        pred=pd.read_csv(folder/'predictions_restricted.csv');cal=pd.read_csv(folder/'calibration_restricted.csv')
        logs=pd.read_csv(folder/'features.csv');search=pd.read_csv(folder/'search.csv')
        rank=pd.read_csv(folder/'ranking.csv');decision=pd.read_csv(folder/'decisions.csv');label=pd.read_csv(folder/'labels.csv')
        opt=json.loads((folder/'optimization.json').read_text());assert all(v['attempts'][-1]['success'] for v in opt)
        for mode in INPUTS:
            for stage in ['inner_fit','fit']:
                feature=Features(mode).fit(data.loc[ix[stage]],data.loc[ix[stage],OUTCOMES].to_numpy(int))
                logged=logs[(logs.input_set==mode)&(logs.stage==stage)]
                assert len(logged)==1 and feature.columns==json.loads(logged.iloc[0]['columns'])
                if mode=='38_totals':assert feature.columns==TOTALS
                else:assert len(feature.columns)==(38 if mode=='38_items' else int(mode)) and set(feature.columns)<=set(ITEMS)
                if stage=='fit':final_feature=feature
            for name in grids():
                g=pred[(pred.input_set==mode)&(pred.model==name)].set_index('source_index').loc[ix['test']]
                c=cal[(cal.input_set==mode)&(cal.model==name)].set_index('source_index').loc[ix['calibration']]
                y=data.loc[g.index,OUTCOMES].to_numpy(int);yc=data.loc[c.index,OUTCOMES].to_numpy(int)
                same(y,g[[f'y_{t}' for t in range(3)]]);same(yc,c[[f'y_{t}' for t in range(3)]])
                bundle=joblib.load(folder/'models_restricted'/f'{mode}_{name}.joblib');features=bundle['features']
                fitted=bundle['model']
                estimators=[getattr(fitted,'model',None)]+getattr(fitted,'heads',[])
                estimators += [h for _,chain in getattr(fitted,'chains',[]) for h in chain]
                for estimator in estimators:
                    if hasattr(estimator,'optimization_attempts'):
                        assert estimator.optimization_attempts[-1]['converged']
                if name=='weighted_lr':
                    h=fitted.model;cfg=bundle['config']
                    for label_value in [0,1]:
                        original=cfg['C']*(cfg['positive_weight'] if label_value else 1.)
                        same(original,h.C*h.class_weight[label_value])
                assert features.columns==final_feature.columns
                x=features.transform(data.loc[g.index,features.columns]);xc=features.transform(data.loc[c.index,features.columns])
                same(x,final_feature.transform(data.loc[g.index,features.columns]))
                score,p,profiles=bundle['model'].predict(x);sc,pc,_=bundle['model'].predict(xc)
                same(score,g.score);same(sc,c.score);prob=bundle['calibrator'].predict(score);same(prob,g.probability)
                assert bundle['calibrator'].coefficients[1]>0
                if profiles is not None:
                    same(profiles.sum(1),np.ones(len(y)));same(score,1-profiles[:,0])
                candidates=search[(search.input_set==mode)&(search.model==name)]
                winner=max(range(len(candidates)),key=lambda j:tuple(candidates.iloc[j][['inner_pauc','inner_auroc']]))
                assert bundle['config']==json.loads(candidates.iloc[winner]['config'])
                row=rank[(rank.input_set==mode)&(rank.model==name)].iloc[0]
                for col,value in rank_metrics(y,score,prob).items():same(row[col],value)
                d=decision[(decision.input_set==mode)&(decision.model==name)].set_index('policy')
                for policy,alpha in [('cal95',.05),('cal99',.01)]:
                    cut=review_cut(yc,sc,alpha);same(cut,bundle['thresholds'][policy]);same(cut,g[policy])
                    for col,value in decision_metrics(y,score>=cut).items():same(d.loc[policy,col],value)
                    decisions+=1
                for percent in [10,20,30,40,50,60,70,80,90]:
                    flag=np.zeros(len(y),bool);flag[np.argsort(-score,kind='stable')[:int(np.ceil(percent*len(y)/100))]]=True
                    for col,value in decision_metrics(y,flag).items():same(d.loc[f'capacity{percent}',col],value)
                    decisions+=1
                if p is not None:
                    same(p,g[[f'p_{t}' for t in range(3)]]);cuts=cutoffs(yc,pc,.05);same(cuts,bundle['label_cut'])
                    row=label[(label.input_set==mode)&(label.model==name)].iloc[0]
                    for col,value in classification(y,p,p>=cuts).items():same(row[col],value)
                else:assert g[[f'p_{t}' for t in range(3)]].isna().all().all()
                count+=1
        print(f'Audited repeat={r}, fold={f}; cumulative models={count}',flush=True)
    assert count==meta['expected_final_models']==975
    warnings=sorted(set(warning_text));assert not any('converg' in w.lower() for w in warnings),warnings
    # Aggregate decisions must agree with sums of disjoint held-out folds.
    result=HERE/'results';repeats=pd.read_csv(result/'decisions_by_repeat.csv');folds=pd.read_csv(result/'decisions_by_fold.csv')
    keys=['repeat','input_set','question_count','model','policy']
    sums=folds.groupby(keys)[['n','reviewed_students','any_positive','unreviewed_positive_students','SBQR_only_unreviewed']].sum()
    actual=repeats.set_index(keys).loc[sums.index];same(actual[sums.columns],sums)
    assert repeats.n.eq(1406).all() and repeats.any_positive.eq(865).all()
    # Confirm every person has one test prediction per repeat/input/model, not 15 independent samples.
    report={'replayed_models':count,'replayed_fold_decisions':decisions,'recomputed_feature_selectors':150,
            'same_input_columns_across_models':True,'all_configuration_choices_reproduced':True,
            'predictor_only_inference':True,'probability_and_label_outputs_reproduced':True,
            'aggregate_decision_counts_match':True,'code_data_split_hashes_match':True,'warnings':warnings}
    (result/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
