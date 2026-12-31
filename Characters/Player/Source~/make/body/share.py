# 옷과 맞닿는 살은 옷·원래 살과 같은 뼈 연결 값을 쓴다. 겨드랑이·다리 사이는 새로 푼 값을 쓰고 경계는 부드럽게 잇는다.
import numpy as np,scipy.sparse as sp,bw3
import os
CR,R0,R1=eval(os.environ.get('ARMPIT','([70,20,596],10,14)'))   # 소년: 팔 값을 옷 속 꺾이는 자리 바로 앞까지 쓴다
P=bw3.P;HW=P.load(P.WEIGHTS);BI=P.BI
def tr(X,names,g):
    V=[];F=[];W=[];o=0
    for n in names:k=f'{n}_{g}';v=P.MESH[k+'/P']*3000;V.append(v);F.append(P.MESH[k+'/F']+o);W.append(HW[k]);o+=len(v)
    V,F,W=np.vstack(V),np.vstack(F),np.vstack(W);i,b,_=P.nearest(X,V,F);c=(V[F[i]]*b[...,None]).sum(1);return (W[F[i]]*b[...,None]).sum(1),np.linalg.norm(c-X,axis=1)
for g in('Boy','Girl'):
    d=np.load(f'fit_{g}.npz');X,F,T=d['P'],d['F'],d['T'];n=len(X);S=np.load(f'r_{g}E.npz')['W'];ax=np.c_[abs(X[:,0]),X[:,1:]]
    e=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0);A=sp.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr();D=sp.diags(1/np.asarray(A.sum(1)).ravel())@A
    W=S.copy();c=np.zeros(n);arm=T[:,0]>.5;leg=T[:,1]>.5;z=X[:,2]
    for sel,names in((arm&(X[:,0]>0),['armL']),(arm&(X[:,0]<0),['armR']),(leg&(X[:,0]>0)&(z>240),['legL']),(leg&(X[:,0]<0)&(z>240),['legR']),(leg&(z<=240),['socks','shoes']),(~arm&~leg&(z>735),['neck']),(~arm&~leg&(z<=735)&(z>520),['top']),(~arm&~leg&(z<=520),['shorts'])):
        i=np.where(sel)[0];w,q=tr(X[i],names,g);W[i]=w;c[i]=np.clip((16-q)/8,0,1)
    ra=np.linalg.norm(ax-[108,20,596],axis=1);r2=np.linalg.norm(ax-np.array(CR),axis=1);c*=np.where(arm,np.clip((r2-R0)/R1,0,1) if g=='Boy' else np.clip((ra-32)/25,0,1),np.clip((ra-10)/20,0,1));c*=np.clip((np.hypot(ax[:,0],np.where(z<385,(z-385)*.5,(z-385)*.8))-20)/40,0,1)
    for _ in range(8):c=np.minimum(c,.4*c+.6*(D@c))
    W=c[:,None]*W+(1-c)[:,None]*S
    for _ in range(3):W=.5*W+.5*(D@W)*1. if 0 else W
    if g=='Boy':  # 겨드랑이: 보이는 팔과 옷 속 옆구리를 고정하고 그 사이를 고르게 푼다
        AR,TR=eval(os.environ.get('PIT','(20,75)'));r3=np.linalg.norm((ax-np.array(eval(os.environ.get('PC','[62,20,600]'))))*[1,.5,1],axis=1);free=(arm&(r3<AR))|(~arm&(r3<TR)&(z<700));full=W.copy()
        for sd,nm in((1,'armL'),(-1,'armR')):
            i=np.where(arm&(X[:,0]*sd>0)&(r3>=AR)&(r3<70))[0];w,q=tr(X[i],[nm],g);k_=np.clip((16-q)/8,0,1)[:,None];full[i]=k_*w+(1-k_)*full[i]
        from scipy.sparse.linalg import splu
        fr=np.where(free)[0];pn=np.where(~free)[0];Lp=sp.eye(n).tocsr()-D.tocsr();W=full;W[fr]=np.clip(splu(Lp[fr][:,fr].tocsc()).solve(-(Lp[fr][:,pn]@full[pn])),0,1)
    # 허벅지 앞·옆 살은 고관절 높이까지 다리 뼈를 따르고 그 위에서 골반으로 넘어간다
    ss=P.smoothstep;h=(1-ss(z,428,492))*ss(ax[:,0],10,44)*(z>372)*(~arm)*np.clip((60-X[:,1])/50,0,1)*ss(z,372,398)
    L=np.zeros_like(W)
    for b,m in(('Left_UpLeg',X[:,0]>0),('RightUpLeg',X[:,0]<=0)):L[m,BI[b]]=1
    W=W*(1-h)[:,None]+L*h[:,None]
    band=(z>360)&(z<540)&~arm
    for _ in range(4):W=np.where(band[:,None],.5*W+.5*(D@W),W)
    for B_,m in((BI['RightUpLeg'],X[:,0]>-.5),(BI['Left_UpLeg'],X[:,0]<.5)):W[:,BI['Hips']]+=np.where(m,W[:,B_],0);W[:,B_]=np.where(m,0,W[:,B_])   # 반대쪽 다리 몫은 골반이 가진다
    k=np.sort(W,1)[:,-4][:,None];W=np.where(W>=np.maximum(k,.004),W,0);W/=W.sum(1,keepdims=True);np.savez(f"r_{g}E2{os.environ.get('OUT','')}.npz",W=W);print(g,'옷과 같은 값을 쓰는 점',(c>.9).mean().round(2),'한 점당 뼈 최대',(W>0).sum(1).max(),'합',W.sum(1).min(),W.sum(1).max());bw3.report(g,W)
