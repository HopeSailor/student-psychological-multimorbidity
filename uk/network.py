"""Three-head residual network with optional private features and tail loss."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp


def tail_loss(score,y,tau=.3):
    positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
    difference=score[negative][None,:]-score[positive][:,None]
    losses=np.logaddexp(0,difference).mean(1)
    normalizer=logsumexp(losses/tau)
    weights=np.exp(losses/tau-normalizer)
    pair_grad=expit(difference)*weights[:,None]/len(negative)
    ds=np.zeros(len(score));ds[positive]=-pair_grad.sum(1);ds[negative]=pair_grad.sum(0)
    return tau*(normalizer-np.log(len(positive))),ds


class MultiRisk:
    def __init__(self,ridge=.003,tail=0.,private=False,width=12,private_width=4,seed=20261129):
        self.ridge,self.tail,self.private=ridge,tail,private
        self.width,self.private_width,self.seed=width,private_width,seed

    def shapes(self,d):
        h=self.width;p=self.private_width
        shapes=[(d,h),(h,),(h,3),(d,3),(3,)]
        if self.private:shapes += [(3,d,p),(3,p),(3,p)]
        return shapes

    def unpack(self,theta,d):
        values=[];offset=0
        for shape in self.shapes(d):
            size=int(np.prod(shape));values.append(theta[offset:offset+size].reshape(shape));offset+=size
        assert offset==len(theta)
        return values

    def objective(self,theta,x,y):
        n,d=x.shape;values=self.unpack(theta,d);u,a,v,w,b=values[:5]
        hidden=np.tanh(x@u+a);score=hidden@v+x@w+b
        if self.private:
            r,c,q=values[5:];local=np.tanh(np.einsum('nd,tdp->ntp',x,r)+c)
            score+=np.einsum('ntp,tp->nt',local,q)
        loss=np.mean(np.logaddexp(0,score)-y*score)
        ds=(expit(score)-y)/(n*3)
        if self.tail:
            for t in range(3):
                rank,gradient=tail_loss(score[:,t],y[:,t])
                loss+=self.tail*rank/3;ds[:,t]+=self.tail*gradient/3
        regularized=[0,2,3]+([5,7] if self.private else [])
        loss+=.5*self.ridge*sum(np.sum(values[i]**2) for i in regularized)
        dh=(ds@v.T)*(1-hidden**2)
        grads=[x.T@dh+self.ridge*u,dh.sum(0),hidden.T@ds+self.ridge*v,x.T@ds+self.ridge*w,ds.sum(0)]
        if self.private:
            dl=ds[:,:,None]*q[None,:,:]*(1-local**2)
            grads += [np.einsum('nd,ntp->tdp',x,dl)+self.ridge*r,
                      dl.sum(0),np.einsum('nt,ntp->tp',ds,local)+self.ridge*q]
        return float(loss),np.concatenate([g.ravel() for g in grads])

    def fit(self,x,y):
        assert y.shape==(len(x),3) and set(np.unique(y))=={0,1}
        rng=np.random.default_rng(self.seed);initial=[]
        for i,shape in enumerate(self.shapes(x.shape[1])):
            scale=.2/np.sqrt(x.shape[1]) if i in [0,5] else .05
            initial.append(rng.normal(0,scale,shape) if i in [0,2,5,7] else np.zeros(shape))
        theta=np.concatenate([v.ravel() for v in initial]);statuses=[]
        for cap in [400,1600]:
            result=minimize(self.objective,theta,args=(x,y),jac=True,method='L-BFGS-B',
                            options={'maxiter':cap,'ftol':1e-9,'gtol':1e-5})
            statuses.append({'success':bool(result.success),'iterations':int(result.nit),
                             'message':str(result.message),'gradient_max':float(np.abs(result.jac).max())})
            theta=result.x
            if result.success:break
        if not result.success:raise RuntimeError(f'Optimizer did not converge: {statuses}')
        self.theta=theta;self.values=self.unpack(theta,x.shape[1]);self.statuses=statuses
        return self

    def decision_function(self,x):
        u,a,v,w,b=self.values[:5];score=np.tanh(x@u+a)@v+x@w+b
        if self.private:
            r,c,q=self.values[5:]
            score+=np.einsum('ntp,tp->nt',np.tanh(np.einsum('nd,tdp->ntp',x,r)+c),q)
        return score

    def predict_proba(self,x):return expit(self.decision_function(x))
