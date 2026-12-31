# 투표로 옷이 덮는 살을 정한다 → hid_{g}.npy (True=끔)
import numpy as np,scipy.sparse as sp
from scipy.sparse.csgraph import connected_components as cc
for g in('Boy','Girl'):
    G=sum(np.load(f'vote_{g}_{k}.npz')['good'] for k in range(4));B=sum(np.load(f'vote_{g}_{k}.npz')['bad'] for k in range(4));d=np.load(f'fit_{g}.npz');X,F=d['P'],d['F'];n=len(F);c=X[F].mean(1)
    I=sp.coo_matrix((np.ones(3*n),(np.repeat(np.arange(n),3),F.ravel())),(n,len(X))).tocsr();S=I@I.T;S.setdiag(0);A=((S>=2)*1.).tocsr();W=((S>=1)*1.).tocsr();M=sp.diags(1/np.asarray(W.sum(1)).ravel())@W
    s=np.sign(G-1.5*B)*np.log1p(abs(G-1.5*B))
    for _ in range(3):s=.5*s+.5*(M@s)
    keep=s>.15;bad=(B>G*.67)&(B>0)
    for _ in range(4):keep|=(W@(keep*1.)>0)&~bad&(s>-.05)          # 안 보이는 쪽으로 네 줄 여유
    for _ in range(3):v=A@(keep*1.);keep=np.where(v>=2,True,np.where(v<=1,False,keep))   # 톱니 정리
    keep&=c[:,2]>118
    def comp(m):
        i=np.where(m)[0];l=cc(A[i][:,i],directed=False)[1];z=np.bincount(l);return i,z[l]
    i,z=comp(keep);keep[i[z<150]]=False;i,z=comp(~keep);keep[i[z<60]]=True
    a=d['T'][:,0][F].max(1)<.5;x=abs(c[:,0]);keep|=a&(B<3)&(((c[:,2]>690)&(x<64))|((c[:,2]>250)&(c[:,2]<452)&(x>32)))
    np.save(f'hid_{g}.npy',~keep);print(g,'남긴 면',keep.sum(),'끈 면',(~keep).sum(),'남긴 면의 나쁜 표',int(B[keep].sum()),'끈 면의 좋은 표',int(G[~keep].sum()),'/',int(G.sum()))
