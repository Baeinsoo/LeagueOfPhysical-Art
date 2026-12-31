# 떼어 낸 머리카락의 톱니 가장자리를 매끈하게 펴고 머리 속으로 묻는다 → e2_{g}.npz
import numpy as np,scipy.sparse as sp
from collections import Counter
from scipy.spatial import cKDTree
for g in('Boy','Girl'):
    e=np.load(f'../bald/e_{g}.npz');p=np.load(f'../bald/p_{g}.npz');q,inv=np.unique(e['V'].round(2),axis=0,return_inverse=True);inv=inv.ravel();F=inv[e['T']];n=len(q)
    S,f=p['S'],p['F'];m=np.cross(S[f[:,1]]-S[f[:,0]],S[f[:,2]]-S[f[:,0]]);N=np.zeros_like(S)
    for i in range(3):np.add.at(N,f[:,i],m)
    N/=np.linalg.norm(N,axis=1)[:,None].clip(1e-9);N*=np.sign(((S-S.mean(0))*N).sum());t=cKDTree(S)
    ok=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]);c=Counter(tuple(sorted((x[i],x[(i+1)%3]))) for x in F[ok].tolist() for i in range(3))
    E=np.array(list(c));bd=np.array([k for k,v in c.items() if v==1]);adj=lambda e:(lambda A:sp.diags(1/np.asarray(A.sum(1)).ravel().clip(1))@A)(sp.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr());A,L=adj(E),adj(bd)
    b=np.zeros(n,bool);b[np.unique(bd)]=True;ring=np.full(n,99);ring[b]=0
    for r in range(1,5):ring[(A@(ring==r-1).astype(float)>0)&(ring>r)]=r
    X=q.copy()
    for _ in range(25):X[b]=(.5*X+.5*(L@X))[b]
    d,i=t.query(X[b]);X[b]=S[i]-N[i]*9
    w=np.interp(ring,[0,1,4,5],[0,1,.25,0])
    for _ in range(30):X=X+(A@X-X)*(.6*w)[:,None]
    h=np.where((ring>0)&(ring<3))[0];d,i=t.query(X[h]);sd=((X[h]-S[i])*N[i]).sum(1);print(g,'가장자리 점',b.sum(),'옮긴 거리 평균/최대',np.linalg.norm(X-q,axis=1)[ring<5].mean().round(1),np.linalg.norm(X-q,axis=1).max().round(1),'머리 밖 거리 1~2줄',np.percentile(sd,[5,50,95]).round(1))
    np.savez(f'e2_{g}.npz',V=X[inv],T=e['T'],uv=e['uv'])
