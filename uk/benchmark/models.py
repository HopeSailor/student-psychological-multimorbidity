"""Comparable risk scorers. All prediction methods accept predictors only."""
import itertools
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from selection import QuestionSet
from prepare import ITEMS
from joint import JointRisk,STATES
from network import MultiRisk

SEED=20261130


class ConvergedLogistic(LogisticRegression):
    """Continue the identical objective when an iteration cap is reached."""
    def fit(self,x,y,**kwargs):
        # sklearn minimizes C * sum_i weight_i * loss_i + penalty.
        # Bound weights by 1 for SAGA's step size and multiply C by the same
        # scale. This preserves the objective, including elastic-net strength.
        self.loss_weight_scale=1.
        if isinstance(self.class_weight,dict):
            self.loss_weight_scale=max(self.class_weight.values())
            self.C*=self.loss_weight_scale
            self.class_weight={k:v/self.loss_weight_scale for k,v in self.class_weight.items()}
        self.optimization_attempts=[]
        for cap in [5000,50000]:
            self.max_iter=cap
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                super().fit(x,y,**kwargs)
            convergence=[w for w in caught if issubclass(w.category,ConvergenceWarning)]
            self.optimization_attempts.append({'cap':cap,'iterations':self.n_iter_.tolist(),'converged':not convergence})
            for w in caught:
                if not issubclass(w.category,ConvergenceWarning):warnings.warn(str(w.message),w.category)
            if not convergence:return self
            self.warm_start=True
        raise RuntimeError(f'Logistic optimization failed: {self.optimization_attempts}')


class Features:
    def __init__(self,mode):self.mode=mode
    def fit(self,frame,y):
        if self.mode=='38_items':
            self.columns=list(ITEMS)
            self.imputer=SimpleImputer(strategy='median').fit(frame[self.columns])
            self.scaler=StandardScaler().fit(self.imputer.transform(frame[self.columns]))
            self.selector=None
        else:
            self.selector=QuestionSet(38 if self.mode=='38_totals' else int(self.mode)).fit(frame,y)
            self.columns=self.selector.columns
        return self
    def transform(self,frame):
        if self.selector is not None:return self.selector.transform(frame)
        return self.scaler.transform(self.imputer.transform(frame[self.columns]))


def logistic(c,weight=1.,elastic=False):
    return ConvergedLogistic(C=c,solver='saga' if elastic else 'lbfgs',
        l1_ratio=.5 if elastic else 0.,max_iter=5000,random_state=SEED,
        class_weight=None if weight==1 else {0:1.,1:weight})


def cat(config,multi=False):
    cfg={k:v for k,v in config.items() if k in ['depth','l2_leaf_reg']}
    if config.get('positive_weight',1)!=1:cfg['class_weights']=[1.,config['positive_weight']]
    return CatBoostClassifier(iterations=250,learning_rate=.04,loss_function='MultiClass' if multi else 'Logloss',
        random_seed=SEED,thread_count=1,allow_writing_files=False,verbose=False,**cfg)


class RiskModel:
    def __init__(self,name,config):self.name,self.config=name,config.copy()
    def fit(self,x,y):
        name,c=self.name,self.config;any_y=y.max(1)
        if name in ['any_lr','weighted_lr']:
            self.model=logistic(c['C'],c.get('positive_weight',1),True).fit(x,any_y)
        elif name in ['any_catboost','weighted_catboost']:
            self.model=cat(c).fit(x,any_y)
        elif name=='any_xgboost':
            self.model=XGBClassifier(n_estimators=250,learning_rate=.04,max_depth=c['max_depth'],
                reg_lambda=c['reg_lambda'],min_child_weight=5,subsample=.8,colsample_bytree=1.,
                random_state=SEED,n_jobs=1,tree_method='hist',eval_metric='logloss').fit(x,any_y)
        elif name in ['br_lr','br_catboost']:
            self.heads=[(logistic(c['C'],elastic=True) if name=='br_lr' else cat(c)).fit(x,y[:,t]) for t in range(3)]
        elif name in ['lp_lr','lp_catboost']:
            profile=(y@np.array([1,2,4])).astype(int)
            self.model=(logistic(c['C']) if name=='lp_lr' else cat(c,True)).fit(x,profile)
        elif name=='chain_lr':
            self.chains=[]
            # All six orders, with exact enumeration at inference (only 3 labels).
            for order in itertools.permutations(range(3)):
                heads=[]
                for j,t in enumerate(order):
                    xx=np.column_stack([x,y[:,list(order[:j])]]) if j else x
                    heads.append(logistic(c['C']).fit(xx,y[:,t]))
                self.chains.append((order,heads))
        elif name=='shared_mlp':
            self.model=MultiRisk(ridge=c['ridge']).fit(x,y)
        elif name in ['joint_profiles','joint_review_tail']:
            self.model=JointRisk(**c).fit(x,y)
        else:raise ValueError(name)
        return self

    def predict(self,x):
        name=self.name
        if name.startswith('any_') or name.startswith('weighted_'):
            return self.model.predict_proba(x)[:,1],None,None
        if name in ['lp_lr','lp_catboost']:
            profiles=np.zeros((len(x),8));profiles[:,self.model.classes_.astype(int)]=self.model.predict_proba(x)
        elif name=='chain_lr':
            profiles=np.zeros((len(x),8))
            for order,heads in self.chains:
                probs=np.ones((len(x),8))
                for state_id,state in enumerate(STATES):
                    for j,t in enumerate(order):
                        xx=np.column_stack([x,np.tile(state[list(order[:j])],(len(x),1))]) if j else x
                        probability=heads[j].predict_proba(xx)[:,1]
                        probs[:,state_id]*=probability if state[t] else 1-probability
                profiles+=probs/len(self.chains)
            assert np.allclose(profiles.sum(1),1)
        elif name in ['joint_profiles','joint_review_tail']:
            profiles=self.model.predict_profiles(x)
        else:
            p=np.column_stack([h.predict_proba(x)[:,1] for h in self.heads]) if name.startswith('br_') else self.model.predict_proba(x)
            score=p.max(1) if self.config['aggregation']=='max' else 1-(1-p).prod(1)
            return score,p,None
        return 1-profiles[:,0],profiles@STATES,profiles


class Calibrator:
    """Positive-slope logistic calibration on reserved calibration records."""
    def fit(self,s,y):
        z=logit(np.clip(s,1e-7,1-1e-7))
        def objective(v):
            f=v[0]+v[1]*z;d=expit(f)-y
            return np.mean(np.logaddexp(0,f)-y*f)+.5e-6*v[1]**2,np.array([d.mean(),np.mean(d*z)+1e-6*v[1]])
        fit=minimize(objective,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(None,None),(1e-4,None)])
        if not fit.success:raise RuntimeError(fit.message)
        self.coefficients=fit.x
        return self
    def predict(self,s):
        z=logit(np.clip(s,1e-7,1-1e-7));a,b=self.coefficients
        return expit(a+b*z)


def grids():
    c=[{'C':v} for v in [.03,.3,3]]
    trees=[{'depth':d,'l2_leaf_reg':l} for d in [3,5] for l in [3.,10.]]
    agg=lambda grid:[dict(cfg,aggregation=a) for cfg in grid for a in ['max','independence_or']]
    return {
        'any_lr':c,
        'weighted_lr':[dict(cfg,positive_weight=w) for cfg in c for w in [2.,5.]],
        'any_catboost':trees,
        'weighted_catboost':[{'depth':d,'l2_leaf_reg':3.,'positive_weight':w} for d in [3,5] for w in [2.,5.]],
        'any_xgboost':[{'max_depth':d,'reg_lambda':l} for d in [2,4] for l in [1.,10.]],
        'br_lr':agg(c),'br_catboost':agg(trees),'chain_lr':c,'lp_lr':c,'lp_catboost':trees,
        'shared_mlp':agg([{'ridge':r} for r in [.003,.03]]),
        'joint_profiles':[{'ridge':r} for r in [.003,.03]],
        'joint_review_tail':[{'ridge':r,'tail':t} for r in [.003,.03] for t in [.2,.6]]}
