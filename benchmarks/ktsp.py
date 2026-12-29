"""k-TSP as described by Tan et al., Bioinformatics 21 (2005) 3896-3904; own implementation of the published algorithm for two classes.
Score of an ordered pair (i,j): Delta = |P(x_i<x_j|C1)-P(x_i<x_j|C2)|; ties by the rank score Gamma, then by index.
Pairs are taken greedily from the top of the list so that no gene occurs twice. Unweighted majority vote.
k is odd, k<=10, and minimises the leave-one-out error of the training samples (all samples of a patient are left out together); the pair
list is recomputed in every fold; ties go to the smallest k."""
import numpy as np, numba as nb
KS=(1,3,5,7,9)

@nb.njit(cache=True)
def top(L0,L1,r0,r1,n0,n1,m):
    p=L0.shape[0]; used=np.zeros(p,nb.boolean); out=np.full((m,3),-1,np.int64)
    for t in range(m):
        bd=-1; bg=-1; bi=-1; bj=-1; bs=0
        for i in range(p):
            if used[i]: continue
            for j in range(p):
                if j==i or used[j]: continue
                s=L1[i,j]*n0-L0[i,j]*n1; d=abs(s)
                if d<bd: continue
                g=abs((r1[i]-r1[j])*n0-(r0[i]-r0[j])*n1)
                if d>bd or g>bg: bd=d; bg=g; bi=i; bj=j; bs=s
        if bi<0: break
        out[t,0]=bi; out[t,1]=bj; out[t,2]=1 if bs>=0 else 0      # class voted for when x_i<x_j
        used[bi]=True; used[bj]=True
    return out

@nb.njit(cache=True)
def add(L,x,w):
    p=len(x)
    for i in range(p):
        a=x[i]
        for j in range(p):
            if a<x[j]: L[i,j]+=w

@nb.njit(cache=True)
def votes(P,x):
    """prediction of the first 1..m pairs (class 0/1)"""
    m=len(P); out=np.zeros(m,np.int64); v=0
    for t in range(m):
        if P[t,0]>=0:
            c=P[t,2] if x[P[t,0]]<x[P[t,1]] else 1-P[t,2]
            v+=1 if c==1 else -1
        out[t]=1 if v>0 else 0
    return out

@nb.njit(cache=True)
def loo(x,y,g,R,L0,L1,r0,r1,n0,n1,m,ng):
    n=len(y); pred=np.full((n,m),-1,np.int64)
    for q in range(ng):
        a0=0; a1=0
        for s in range(n):
            if g[s]==q:
                if y[s]==1: a1+=1
                else: a0+=1
        if n0-a0==0 or n1-a1==0: continue                       # a class would vanish: counted as wrong for every k
        for s in range(n):
            if g[s]==q:
                if y[s]==1: add(L1,x[s],-1); r1-=R[s]
                else: add(L0,x[s],-1); r0-=R[s]
        P=top(L0,L1,r0,r1,n0-a0,n1-a1,m)
        for s in range(n):
            if g[s]==q:
                pred[s]=votes(P,x[s])
                if y[s]==1: add(L1,x[s],1); r1+=R[s]
                else: add(L0,x[s],1); r0+=R[s]
    return pred

class KTSPTan:
    def fit(self,x,y,g,cv=True):
        from scipy.stats import rankdata
        x=np.ascontiguousarray(x,float); y=np.asarray(y,np.int64); assert np.isfinite(x).all() and set(np.unique(y))<={0,1}
        g=np.unique(g,return_inverse=True)[1].ravel().astype(np.int64); self.const=None
        if len(np.unique(y))<2: self.const=int(y[0]); self.k=self.k_ba=0; return self
        R=(rankdata(x,axis=1)*2).astype(np.int64); p=x.shape[1]; L=[np.zeros((p,p),np.int64) for _ in(0,1)]; m=min(KS[-1],p//2)
        for s in range(len(y)): add(L[y[s]],x[s],1)
        r=[R[y==c].sum(0) for c in(0,1)]; n0,n1=int((y==0).sum()),int((y==1).sum())
        self.P=top(L[0],L[1],r[0],r[1],n0,n1,m)
        if cv:
            pr=loo(x,y,g,R,L[0].copy(),L[1].copy(),r[0].copy(),r[1].copy(),n0,n1,m,int(g.max())+1); ks=[k for k in KS if k<=m]; self.pr=pr
            err=[np.mean(pr[:,k-1]!=y) for k in ks]; ber=[.5*np.mean(pr[y==0,k-1]!=0)+.5*np.mean(pr[y==1,k-1]!=1) for k in ks]
            self.err=err; self.k=ks[int(np.argmin(np.round(err,12)))]; self.k_ba=ks[int(np.argmin(np.round(ber,12)))]
        return self
    def predict_all(self,x):
        """matrix samples x (1..9 pairs)"""
        if self.const is not None: return np.full((len(x),KS[-1]),self.const)
        o=np.array([votes(self.P,np.ascontiguousarray(r,float)) for r in x]); 
        return o if o.shape[1]==KS[-1] else np.pad(o,((0,0),(0,KS[-1]-o.shape[1])),mode='edge')
