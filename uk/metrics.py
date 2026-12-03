"""Keep label-classification errors separate from student-review coverage."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,brier_score_loss

DOMAINS=['depression','anxiety','SBQR']


def selection(y,p):
    return (float(np.mean([roc_auc_score(1-y[:,t],-p[:,t],max_fpr=.1) for t in range(3)])),
            float(np.mean([roc_auc_score(y[:,t],p[:,t]) for t in range(3)])))


def cutoffs(y,p,alpha):
    cuts=[]
    for t in range(3):
        positive=p[y[:,t]==1,t];k=int(np.floor(alpha*(len(positive)+1)))
        cuts.append(float(np.sort(positive)[k-1]) if k else 0.)
    return np.array(cuts)


def ranking(y,p):
    result={}
    for t,name in enumerate(DOMAINS):
        result[name+'_auroc']=roc_auc_score(y[:,t],p[:,t])
        result[name+'_auprc']=average_precision_score(y[:,t],p[:,t])
        result[name+'_pauc']=roc_auc_score(1-y[:,t],-p[:,t],max_fpr=.1)
        result[name+'_brier']=brier_score_loss(y[:,t],p[:,t])
    result['macro_auroc']=np.mean([result[d+'_auroc'] for d in DOMAINS])
    result['macro_pauc']=np.mean([result[d+'_pauc'] for d in DOMAINS])
    return result


def review(y,flag):
    positive=y.max(1).astype(bool);only=(y[:,2]==1)&(y[:,:2].sum(1)==0)
    result={'n':len(y),'reviewed_students':int(flag.sum()),'review_fraction':float(flag.mean()),
            'any_positive':int(positive.sum()),'unreviewed_positive_students':int((positive&~flag).sum()),
            'any_review_sensitivity':float(flag[positive].mean()),
            'review_false_positive_students':int((~positive&flag).sum()),
            'SBQR_only_unreviewed':int((only&~flag).sum())}
    for t,name in enumerate(DOMAINS):
        take=y[:,t]==1
        result[name+'_review_sensitivity']=float(flag[take].mean())
    return result


def classification(y,p,pred):
    truth=y.astype(bool);only=(y[:,2]==1)&(y[:,:2].sum(1)==0)
    result={**ranking(y,p),**review(y,pred.any(1)),
            'exact_profile_accuracy':float((truth==pred).all(1).mean()),
            'hamming_loss':float((truth!=pred).mean()),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'burden_count_mae':float(np.abs(y.sum(1)-pred.sum(1)).mean()),
            'students_with_any_missed_true_label':int((truth&~pred).any(1).sum()),
            'SBQR_only_label_missed':int((only&~pred[:,2]).sum()),
            'SBQR_only_exact_profile_correct':int((only&(truth==pred).all(1)).sum())}
    for t,name in enumerate(DOMAINS):
        pos=truth[:,t];f=pred[:,t]
        result[name+'_positive']=int(pos.sum());result[name+'_label_fn']=int((pos&~f).sum())
        result[name+'_label_fp']=int((~pos&f).sum())
        result[name+'_label_sensitivity']=float(f[pos].mean())
        result[name+'_label_specificity']=float((~f[~pos]).mean())
    return result
