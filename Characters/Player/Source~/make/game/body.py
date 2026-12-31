# 두 몸을 같은 순서로 줄인다(점은 원래 점 중에서 고른다 → 뼈 연결 값도 그대로 쓴다) → body_{g}.npz
import numpy as np,heapq,sys
G=('Boy','Girl');D={g:np.load(f'../body/fit_{g}.npz') for g in G};F=D['Boy']['F'].copy();assert (F==D['Girl']['F']).all()
X=np.stack([D[g]['P'] for g in G]);W=np.stack([np.load(f'../body/r_{g}E2.npz')['W'] for g in G]);H=np.stack([np.load(f'../body/hid_{g}.npy') for g in G]);n=X.shape[1];goal=int(sys.argv[1])
def nor(x,f):m=np.cross(x[...,f[:,1],:]-x[...,f[:,0],:],x[...,f[:,2],:]-x[...,f[:,0],:]);return m
m=nor(X,F);ar=np.linalg.norm(m,axis=-1);u=m/ar[...,None].clip(1e-9);Q=np.zeros((2,n,4,4));p=np.concatenate([u,-(u*X[:,F[:,0]]).sum(-1)[...,None]],-1);K=np.einsum('gfi,gfj->gfij',p,p)*ar[...,None,None]
for g in range(2):
    for i in range(3):np.add.at(Q[g],F[:,i],K[g])
from collections import Counter
E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1);ue,c=np.unique(E,axis=0,return_counts=True);lock=np.zeros(n,bool);lock[ue[c==1].ravel()]=True
#  켜고 끄는 살의 경계는 그대로 둔다
for g in range(2):
    on=np.zeros(n,bool);off=np.zeros(n,bool);on[F[~H[g]].ravel()]=True;off[F[H[g]].ravel()]=True;lock|=on&off
fs=[set() for _ in range(n)]
for i,f in enumerate(F.tolist()):
    for v in f:fs[v].add(i)
F=F.tolist();alive=[True]*len(F);dead=np.zeros(n,bool);h1=np.concatenate([X,np.ones((2,n,1))],-1);left=len(F);ver=np.zeros(n,int)
def nb(v):return {a for i in fs[v] for a in F[i] if a!=v}
def cost(v,t):  # v를 t로
    q=Q[:,v];d=h1[:,t];e=np.einsum('gi,gij,gj->',d,q,d);w=((W[:,v]-W[:,t])**2).sum();l=((X[:,v]-X[:,t])**2).sum();return float(e+l*(w*90+.02*l**.5)+1e-4*l)
hp=[]
def push(v):
    if lock[v] or dead[v]:return
    c=min((cost(v,t),t) for t in nb(v));heapq.heappush(hp,(c[0],int(v),c[1],int(ver[v])))
for v in range(n):push(v)
while left>goal and hp:
    c,v,t,k=heapq.heappop(hp)
    if dead[v] or k!=ver[v]:continue
    best=None
    for c2,t2 in sorted((cost(v,t2),t2) for t2 in nb(v))[:5]:
        if len(nb(v)&nb(t2))!=2:continue
        keep=[i for i in fs[v] if t2 not in F[i]];a=np.array([F[i] for i in keep]);b=np.where(a==v,t2,a);m0,m1=nor(X,a),nor(X,b);l0,l1=np.linalg.norm(m0,axis=-1),np.linalg.norm(m1,axis=-1)
        if ((m0*m1).sum(-1)<.75*l0*l1).any():continue
        L=sum(((X[:,b[:,i]]-X[:,b[:,(i+1)%3]])**2).sum(-1) for i in range(3))
        if (l1*2*3**.5/L<.22).any():continue
        if len(nb(t2))+len(nb(v))-4>9:continue
        best=t2;break
    if best is None:continue
    t=best;ring=nb(v)
    for i in list(fs[v]):
        if t in F[i]:
            for a in F[i]:fs[a].discard(i)
            alive[i]=False;left-=1
        else:F[i]=[t if a==v else a for a in F[i]];fs[t].add(i)
    fs[v]=set();dead[v]=True;Q[:,t]+=Q[:,v]
    for a in ring:ver[a]+=1;push(a)
al=np.array(alive);F=np.array(F)[al];us,inv=np.unique(F,return_inverse=True);F2=inv.reshape(-1,3)
for i,g in enumerate(G):
    x=X[i][us];np.savez(f'body_{g}.npz',P=x,F=F2,W=W[i][us],hid=H[i][al],T=D[g]['T'][us],N0=0)
    from scipy.spatial import cKDTree
    d=cKDTree(x[F2].mean(1));import numpy as _;m=nor(x,F2);l=np.linalg.norm(m,axis=1);L=sum(((x[F2[:,j]]-x[F2[:,(j+1)%3]])**2).sum(-1) for j in range(3));q=l*2*3**.5/L
    print(g,'면',len(F2),'보이는 면',(~H[i][al]).sum(),'점',len(us),'면 모양 평균',q.mean().round(2),'하위5%',np.quantile(q,.05).round(2),'가늘음',(q<.2).sum())
