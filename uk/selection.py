"""Train-only fixed question-budget selection; no outcome answers at inference."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from prepare import ITEMS,TOTALS


class QuestionSet:
    def __init__(self,budget):self.budget=budget

    def fit(self,frame,y):
        if self.budget==38:
            self.columns=list(TOTALS);self.ranking=list(ITEMS)
        else:
            imp=SimpleImputer(strategy='median');scale=StandardScaler()
            x=scale.fit_transform(imp.fit_transform(frame[ITEMS]))
            weights=np.column_stack([np.abs(LogisticRegression(C=.1,max_iter=2000,solver='lbfgs').fit(x,y[:,t]).coef_[0]) for t in range(3)])
            # Equalize overall coefficient mass across outcomes; preserve each
            # outcome rather than ranking items on a collapsed any-positive label.
            relevance=(weights/np.maximum(weights.sum(0),1e-12)).mean(1)
            relevance/=max(relevance.max(),1e-12)
            corr=np.abs(np.corrcoef(x,rowvar=False));corr=np.nan_to_num(corr)
            selected=[]
            for _ in range(self.budget):
                utility=relevance.copy()
                if selected:utility-=.25*corr[:,selected].max(1)
                utility[selected]=-np.inf
                selected.append(int(np.argmax(utility)))
            self.columns=[ITEMS[j] for j in selected]
            self.ranking=self.columns.copy()
        self.imputer=SimpleImputer(strategy='median').fit(frame[self.columns])
        self.scaler=StandardScaler().fit(self.imputer.transform(frame[self.columns]))
        return self

    def transform(self,frame):
        return self.scaler.transform(self.imputer.transform(frame[self.columns]))
