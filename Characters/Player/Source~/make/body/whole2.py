"""몸 격자 + 손 = 온전한 몸 하나. 두 몸의 점·면 번호가 같다. 결과 단위 mm(게임 크기)."""
import sys,numpy as np, body as B0, body2 as B
ICP=dict(Boy=(1.115,[263.1,-.8,450.2],[[0.9607,0.0169,0.2769],[-0.0331,0.9979,0.0541],[-0.2754,-0.0612,0.9593]]),Girl=(1.044,[264.4,-8.3,452.9],[[0.9693,0.0356,0.2434],[-0.0564,0.9952,0.0794],[-0.2394,-0.0907,0.9667]]))
from collections import Counter
SRC='../../../Archive~/2026-12-original/Source~'
d=np.load(SRC+'/player_mesh.npz')
def hand():
    P,F=d['armL_Boy/P']*3000,d['armL_Boy/F']; _,f,i=np.unique(np.round(P,3),axis=0,return_index=True,return_inverse=True);P=P[f];F=i.ravel()[F]
    F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]; t=(P-B0.SH)@B0.U; F=F[(t[F]>178).all(1)]
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
    l=cc(sp.coo_matrix((np.ones(F.size),(F.ravel(),np.roll(F,1,1).ravel())),(len(P),)*2))[1]; F=F[l[F[:,0]]==np.bincount(l[F[:,0]]).argmax()]
    u=np.unique(F);m=np.zeros(len(P),int);m[u]=np.arange(len(u));return P[u],m[F]
def loop(F):
    e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);c=Counter(map(tuple,np.sort(e,1)));nx={a:b for a,b in e.tolist() if c[min(a,b),max(a,b)]==1}
    best=[]
    left=set(nx)
    while left:
        s=left.pop();q=[s];v=nx[s]
        while v!=s and v in left:left.discard(v);q.append(v);v=nx[v]
        if len(q)>len(best):best=q
    return best
HP,HF=hand();HL=loop(HF)
def zipper(P,a,b,ax):
    """두 고리를 각도 순서로 엮는다. a=몸 쪽, b=손 쪽"""
    e2=np.cross(B.U,[0,1,0])*[ax,1,1];e1=np.array([0,1.,0])
    def go(r):
        q=P[r];c=q.mean(0);w=np.arctan2((q-c)@e1,(q-c)@e2);o=np.argsort(w);return [r[k] for k in o],w[o]
    a,wa=go(a)
    q=P[b];c=q.mean(0);wb=np.unwrap(np.arctan2((q-c)@e1,(q-c)@e2))
    if wb[-1]<wb[0]:b=b[::-1];q=P[b];wb=np.unwrap(np.arctan2((q-c)@e1,(q-c)@e2))
    k=int(np.argmin(np.mod(wb-wa[0],2*np.pi)));b=b[k:]+b[:k];q=P[b];wb=np.maximum.accumulate(np.unwrap(np.arctan2((q-c)@e1,(q-c)@e2)));wb=wb-2*np.pi*np.round((wb[0]-wa[0])/(2*np.pi));i=j=0;T=[];n,m=len(a),len(b)
    A=np.r_[wa,wa+2*np.pi];Bw=np.r_[wb,wb+2*np.pi]
    while i<n or j<m:
        if j>=m or(i<n and A[i+1]<=Bw[j+1]): T.append([a[i%n],a[(i+1)%n],b[j%m]]);i+=1
        else: T.append([a[i%n],b[(j+1)%m],b[j%m]]);j+=1
    return np.array(T)
def make(g):
    b=np.load(f'body2_{g}.npz');P=b[g+'/P'];Q=b[g+'/F'];fs=b[g+'/FS'];x=np.abs(P)*[1,0,0]+P*[0,1,1]
    e=np.sort(np.vstack([Q[:,[i,(i+1)%4]] for i in range(4)]),1);E,c=np.unique(e,axis=0,return_counts=True);bd=np.unique(E[c==1]);bd=bd[P[bd,2]<800]
    s,T0,R=ICP[g];H=(HP-B0.WR)@np.array(R).T*s+np.array(T0)
    # 손목 가까운 곳만 새 팔의 겉면에 맞춘다
    t=(H-B.SH)@B.U;print(g,'손 시작',t.min().round(),t.max().round());ed=np.vstack([HF[:,[0,1]],HF[:,[1,2]],HF[:,[2,0]]])
    k=np.clip((292-t)/44,0,1);k=k*k*(3-2*k)
    for it in range(12):   # 겉면으로 붙이면서 이웃과 고르게 편다
        S=np.zeros_like(H);c=np.zeros(len(H))
        for i,j in((0,1),(1,0)):np.add.at(S,ed[:,i],H[ed[:,j]]);np.add.at(c,ed[:,i],1)
        L=S/c[:,None]-H;L[HL]=0;q=H+L*(.5*np.clip((275-t)/30,0,1))[:,None];H=q+(B.project(q,B.PARAM[g],3)-q)*k[:,None]
    n=len(P);PP=np.vstack([P,H,H*[-1,1,1]]);T=[np.vstack([Q[:,[0,1,2]],Q[:,[0,2,3]]]),HF+n,HF[:,::-1]+n+len(H)]
    for sgn,off in((1,n),(-1,n+len(H))):
        z=zipper(PP,[int(i) for i in bd if P[i,0]*sgn>0],[i+off for i in HL],sgn)
        c=np.cross(PP[z[:,1]]-PP[z[:,0]],PP[z[:,2]]-PP[z[:,0]]);m=PP[z].mean(1);axis=(B.SH+((m*[sgn,1,1]-B.SH)@B.U)[:,None]*B.U)*[sgn,1,1]
        if np.einsum('ij,ij->i',c,m-axis).sum()<0:z=z[:,::-1]
        T.append(z)
    global TAG;TAG=np.vstack([b[g+'/T'],np.tile([1.,0],(2*len(H),1))]);suit=np.r_[fs,fs,np.zeros(sum(map(len,T[1:])),bool)];return PP,np.vstack(T),suit
if __name__=='__main__':
    out={}
    for g in('Boy','Girl'):
        P,F,s=make(g)
        if g=='Boy':F0=F
        F=F0; out.update({g+'/P':P,g+'/F':F,g+'/FS':s,g+'/T':TAG})
        e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1);E,c=np.unique(e,axis=0,return_counts=True)
        z=P[np.unique(E[c==1])]; F.shape;print(g,'점',len(P),'삼각',len(F),'열린 변',(c==1).sum(),'(목 위 %d)'%(P[E[c==1]][:,0,2]>800).sum(),'셋 이상 만나는 변',(c>2).sum())
    np.savez('whole2.npz',**out)
