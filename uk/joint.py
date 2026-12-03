"""Eight-profile conditional model: three marginals and a coherent review score.

The three labels are never mutually exclusive. The mutually exclusive states
are their eight possible combinations, including 000 and 111.
"""
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
from network import tail_loss

STATES=np.array([[i&1,(i>>1)&1,(i>>2)&1] for i in range(8)],float)
INTERACTIONS=np.column_stack([STATES[:,0]*STATES[:,1],STATES[:,0]*STATES[:,2],
                              STATES[:,1]*STATES[:,2],STATES.prod(1)])


class JointRisk:
    def __init__(self,ridge=.003,tail=0.):
        self.ridge,self.tail=ridge,tail

    def unpack(self,theta,d):
        return theta[:d*3].reshape(d,3),theta[d*3:d*3+3],theta[-4:]

    def objective(self,theta,x,y):
        n,d=x.shape;w,b,c=self.unpack(theta,d)
        energy=(x@w+b)@STATES.T+INTERACTIONS@c
        q=softmax(energy,axis=1);profile=(y@np.array([1,2,4])).astype(int)
        loss=np.mean(logsumexp(energy,axis=1)-energy[np.arange(n),profile])
        de=q.copy();de[np.arange(n),profile]-=1;de/=n
        if self.tail:
            # Odds of any positive state versus the all-negative state.
            review_logit=logsumexp(energy[:,1:],axis=1)-energy[:,0]
            value,gradient=tail_loss(review_logit,y.max(1))
            loss+=self.tail*value
            de[:,0]-=self.tail*gradient
            de[:,1:]+=self.tail*gradient[:,None]*softmax(energy[:,1:],axis=1)
        ds=de@STATES
        loss+=.5*self.ridge*(np.sum(w*w)+np.sum(c*c))
        gradient=np.concatenate([(x.T@ds+self.ridge*w).ravel(),ds.sum(0),
                                 INTERACTIONS.T@de.sum(0)+self.ridge*c])
        return float(loss),gradient

    def fit(self,x,y):
        assert y.shape==(len(x),3) and set(np.unique(y))=={0,1}
        theta=np.zeros(x.shape[1]*3+7);self.statuses=[]
        for cap in [400,1600]:
            result=minimize(self.objective,theta,args=(x,y),jac=True,method='L-BFGS-B',
                            options={'maxiter':cap,'ftol':1e-9,'gtol':1e-5})
            self.statuses.append({'success':bool(result.success),'iterations':int(result.nit),
                                  'message':str(result.message),'gradient_max':float(np.abs(result.jac).max())})
            theta=result.x
            if result.success:break
        if not result.success:raise RuntimeError(self.statuses)
        self.values=self.unpack(theta,x.shape[1]);self.theta=theta
        return self

    def predict_profiles(self,x):
        w,b,c=self.values
        return softmax((x@w+b)@STATES.T+INTERACTIONS@c,axis=1)

    def predict_proba(self,x):return self.predict_profiles(x)@STATES

    def predict_review(self,x):return 1-self.predict_profiles(x)[:,0]
