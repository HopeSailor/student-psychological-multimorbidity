"""Build all benchmark tables, retaining weak as well as strong candidates."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from run import decision_metrics

HERE=Path(__file__).parent
GROUP=['repeat','input_set','question_count','model']


def flags_for(g,policy):
    if policy in ['cal95','cal99']:return g.score.to_numpy()>=g[policy].to_numpy()
    percent=int(policy.removeprefix('capacity'));flag=pd.Series(False,index=g.index)
    for _,part in g.groupby('fold'):
        ix=np.argsort(-part.score.to_numpy(),kind='stable')[:int(np.ceil(percent*len(part)/100))]
        flag.loc[part.index[ix]]=True
    return flag.to_numpy()


def main():
    raw=HERE/'outputs';out=HERE/'results';out.mkdir(exist_ok=True)
    assert (raw/'complete.json').is_file()
    folders=[raw/f'r{r}_f{f}' for r in range(3) for f in range(5)]
    data={name:pd.concat([pd.read_csv(p/(name+'.csv')) for p in folders],ignore_index=True)
          for name in ['predictions_restricted','ranking','decisions','labels','search','features']}
    for name,table in data.items():
        if name not in ['predictions_restricted','features']:table.to_csv(out/(name+'_by_fold.csv'),index=False)
    pred=data['predictions_restricted'];rows=[]
    for keys,g in pred.groupby(GROUP):
        assert len(g)==1406 and g.source_index.nunique()==1406
        y=g[[f'y_{t}' for t in range(3)]].to_numpy(int)
        for policy in ['cal95','cal99']+[f'capacity{p}' for p in [10,20,30,40,50,60,70,80,90]]:
            flag=flags_for(g,policy)
            rows.append({**dict(zip(GROUP,keys)),'policy':policy,**decision_metrics(y,flag)})
    repeat=pd.DataFrame(rows);repeat.to_csv(out/'decisions_by_repeat.csv',index=False)
    cols=[c for c in repeat if c not in GROUP+['policy']]
    keys=GROUP[1:]+['policy'];mean=repeat.groupby(keys)[cols].mean().reset_index()
    mean.to_csv(out/'decisions_mean.csv',index=False)
    repeat.groupby(keys)[cols].agg(['min','max']).to_csv(out/'decisions_repeat_ranges.csv')
    rankcols=[c for c in data['ranking'] if c not in GROUP+['fold']]
    ranking=data['ranking'].groupby(GROUP[1:])[rankcols].mean().reset_index()
    ranking.to_csv(out/'ranking_mean.csv',index=False)
    rankrepeat=data['ranking'].groupby(GROUP)[rankcols].mean().reset_index()
    rankrepeat.to_csv(out/'ranking_by_repeat.csv',index=False)
    main=ranking.copy()
    for policy in ['cal95','cal99','capacity60','capacity80','capacity90']:
        cols=['review_fraction','reviewed_students','any_review_sensitivity','unreviewed_positive_students',
              'review_ppv','SBQR_only_unreviewed','depression_review_sensitivity','anxiety_review_sensitivity','SBQR_review_sensitivity']
        part=mean[mean.policy.eq(policy)][GROUP[1:]+cols].rename(columns={c:policy+'_'+c for c in cols})
        main=main.merge(part,on=GROUP[1:],validate='one_to_one')
    main.to_csv(out/'all_results.csv',index=False)
    main[main.input_set.eq('9')].to_csv(out/'table1_same_9_questions.csv',index=False)
    main[main.model.isin(['any_lr','any_catboost','joint_profiles','joint_review_tail'])].to_csv(out/'table2_burden_tradeoffs.csv',index=False)
    labelcols=[c for c in data['labels'] if c not in GROUP+['fold']]
    data['labels'].groupby(GROUP[1:])[labelcols].mean().to_csv(out/'tableS_label_metrics.csv')
    # Selection frequencies are descriptive, never used to redefine the tested subsets.
    feature=[]
    for folder in folders:
        table=pd.read_csv(folder/'features.csv')
        for _,row in table[table.stage.eq('fit')].iterrows():
            for column in json.loads(row['columns']):feature.append({'input_set':row.input_set,'item':column})
    pd.DataFrame(feature).groupby(['input_set','item']).size().rename('selected_fits_of_15').to_csv(out/'question_frequency.csv')
    # Paired participant bootstrap conditional on saved out-of-fold decisions.
    # Each participant contributes one average loss across repeats, not 3 independent rows.
    losses={}
    for (mode,name),g in pred.groupby(['input_set','model']):
        arrays=[]
        for r,part in g.groupby('repeat'):
            flag=flags_for(part,'capacity80');positive=part[[f'y_{t}' for t in range(3)]].max(axis=1).to_numpy(bool)
            arrays.append(pd.Series((positive&~flag).astype(float),index=part.source_index).sort_index().to_numpy())
        losses[mode,name]=np.mean(arrays,axis=0)
    rng=np.random.default_rng(20261130);samples=rng.integers(0,1406,size=(2000,1406));paired=[]
    contrasts=[(('9','joint_profiles'),('9',name)) for name in ['any_lr','any_catboost','any_xgboost','br_lr','chain_lr','lp_lr','lp_catboost']]
    contrasts += [((q,name),('38_items',name)) for q in ['6','9'] for name in ['any_lr','any_catboost','joint_profiles']]
    for candidate,reference in contrasts:
        diff=losses[reference]-losses[candidate];bootstrap=diff[samples].sum(1);lo,hi=np.quantile(bootstrap,[.025,.975])
        paired.append({'candidate_input':candidate[0],'candidate':candidate[1],'reference_input':reference[0],'reference':reference[1],
                       'mean_fewer_missed_students':diff.sum(),'conditional_ci_low':lo,'conditional_ci_high':hi,
                       'interpretation':'Positive = candidate misses fewer; fixed-fit/fixed-list participant bootstrap, exploratory unadjusted intervals'})
    pd.DataFrame(paired).to_csv(out/'paired_conditional_comparisons.csv',index=False)
    notes={'n_independent_students':1406,'any_positive':865,'SBQR_only':96,'repeats':3,'folds':5,
           'review_capacity80_actual':1126,'review_capacity60_actual':846,'review_capacity90_actual':1266,
           'cal95':'Target chosen on calibration set; table shows actual held-out recall, not guaranteed 95%',
           'rank':'Means of 15 fold-level statistics; decisions first aggregated over each repeat then averaged',
           'intervals':'Repeat ranges are not CI. Paired bootstrap is conditional on fitted models and fixed saved lists; no full training/selection uncertainty or multiplicity correction.',
           'missing':'Binary baselines do not output 3 label scores; label table excludes them, not fabricated labels',
           'low_burden':'3/6/9 items save 92.1/84.2/76.3% predictor items relative to 38; no observed completion-time or teacher-time savings measured'}
    (out/'notes.json').write_text(json.dumps(notes,indent=2))
    columns=['model','any_auroc','calibrated_brier','cal95_review_fraction','cal95_any_review_sensitivity',
             'capacity80_unreviewed_positive_students','capacity80_SBQR_only_unreviewed']
    print(main[main.input_set.eq('9')][columns].round(4).to_string(index=False))


if __name__=='__main__':main()
