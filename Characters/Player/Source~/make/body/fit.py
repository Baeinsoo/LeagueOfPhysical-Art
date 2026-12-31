# 새 몸의 격자는 그대로 두고 모양만 지금 게임 캐릭터에 맞춘다. 결과 fit_{g}.npz (mm, 원래 뼈대 기준)
import sys,numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
sys.argv=[sys.argv[0]]+sys.argv[1:]
import whole2 as w2, j0, bw2
P=bw2.P;BI=P.BI;near=P.nearest;O,N=j0.O,j0.N;M=w2.d;g=sys.argv[1]
d=np.load('whole2.npz');X0=d[g+'/P'];F=d[g+'/F'];tag=d[g+'/T'];W=np.load(f'v_{g}E.npz')['W'];n=len(X0)
def fn(V,F):
    m=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);return m/np.linalg.norm(m,axis=1)[:,None].clip(1e-9)
def vn(V,F):
    m=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);S=np.zeros_like(V)
    for i in range(3):np.add.at(S,F[:,i],m)
    return S/np.linalg.norm(S,axis=1)[:,None].clip(1e-9)
def rot(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);v=np.cross(a,b);c=a@b;K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+K+K@K/(1+c)
# 1) 뼈 자리 차이만큼 먼저 옮긴다
X1=np.zeros_like(X0)
for b,i in BI.items():
    if W[:,i].max()<=0:continue
    R=np.eye(3);s=1.
    if any(k in b for k in('Arm','Hand')):
        S='Left_' if b.startswith('Left') else 'Right';R=rot(N[S+'Hand']-N[S+'Arm'],O[S+'Hand']-O[S+'Arm']);s=.84
    X1+=W[:,i:i+1]*(O[b]+s*(X0-N[b])@R.T)
# 2) 손은 원래 손 그대로
nh=len(w2.HP);nb=n-2*nh;H=w2.HP.copy();T=M[f'armL_{g}/P']*3000;tr=cKDTree(T);s,R,t=1.,np.eye(3),np.zeros(3);k0=(H-w2.B0.SH)@w2.B0.U>200
if g=='Girl':
    for _ in range(80):
        Y=s*H[k0]@R.T+t;dd,i=tr.query(Y);k=dd<=np.percentile(dd,90);A,B=H[k0][k],T[i[k]];ca,cb=A.mean(0),B.mean(0);u,S,v=np.linalg.svd((B-cb).T@(A-ca));R=u@v;s=S.sum()/((A-ca)**2).sum();t=cb-s*R@ca
    H=s*H@R.T+t
dd=tr.query(H)[0];print(g,'손 크기',round(s,3),'원래 손과 거리 평균/최대',dd.mean().round(2),dd.max().round(2))
X1[nb:nb+nh]=H;X1[nb+nh:]=H*[-1,1,1]
z_=X1[:,2];X1[:,2]=np.where(z_>748,748+(z_-748)*.52,z_)   # 목 칸을 촘촘히: 머리 속으로 55mm쯤만 들어간다
q=X1;win=np.clip((q[:,2]-300)/45,0,1)*np.clip((470-q[:,2])/60,0,1)*(tag[:,0]<.5);X1[:,2]+=34*np.exp(-(q[:,0]/24)**2)*win
IN=float(__import__('os').environ.get('INNER','26')) if g=='Boy' else 0.
if IN:
    q=np.c_[abs(X1[:,0]),X1[:,1:]];h=np.exp(-(((q-[88,20,598])*[1,.55,1])**2).sum(1)/(2*20**2))*(q[:,2]>520);X1[:,0]-=np.sign(X1[:,0])*IN*h;X1[:,2]+=6*h
# 3) 보이는 살은 원래 겉면에, 가려진 살은 옷 안쪽에
SH=O['Left_Arm'];U=(O['Left_Hand']-SH)/np.linalg.norm(O['Left_Hand']-SH);ax=lambda q:np.c_[abs(q[:,0]),q[:,1:]]
def ref(names,cond):
    V=[];G=[];o=0
    for k in names:
        v=M[f'{k}_{g}/P']*3000;f=M[f'{k}_{g}/F'];f=f[cond(v[f].mean(1),fn(v,f))];V.append(v);G.append(f+o);o+=len(v)
    V=np.vstack(V);G=np.vstack(G);return V,G,fn(V,G)
def armc(c,m):
    q=ax(c)-SH;t=q@U;r=q-t[:,None]*U;m=m*np.c_[np.sign(c[:,0]),np.ones((len(c),2))];r/=np.linalg.norm(r,axis=1)[:,None].clip(1e-9);return ((t>(22 if g=='Girl' else 2))&((r*m).sum(1)>.35))|((t>-30)&(m[:,2]>(.45 if g=='Girl' else -.35))&((r*m).sum(1)>.35 if g=='Boy' else True))
def rad(c,m):
    q=ax(c)-[83,20,0];q[:,2]=0;m=m*np.c_[np.sign(c[:,0]),np.ones((len(c),2))];return (q*m).sum(1)/np.linalg.norm(q,axis=1).clip(1e-9)>.35
RA=ref(['armL','armR'],armc);RL=ref(['legL','legR'],lambda c,m:rad(c,m)&(c[:,2]>228)&(c[:,2]<385));RS=ref(['socks'],lambda c,m:rad(c,m)&(c[:,2]>100)&(c[:,2]<246))
RN=ref(['neck'],lambda c,m:(c[:,2]>735)&((c-[0,18,0])*[1,1,0]*m).sum(1).__gt__(0))
e=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0);A=sp.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr();L=sp.diags(1/np.asarray(A.sum(1)).ravel())@A-sp.eye(n)
pos=ax(X1);ta=(pos-SH)@U;fixed=np.zeros(n,bool);fixed[nb:]=ta[nb:]>206
armv=(tag[:,0]>.5)&~fixed&(ta<206);legv=(tag[:,1]>.5);z=X1[:,2];neckv=(z>745)&~armv
# 옷 안쪽 면까지의 여유: 각 점에서 가장 가까운 옷 겉면(겉으로 향한 면)보다 안쪽 6mm
CT=ref(['top','shorts'],lambda c,m:(((c-[0,14,0])*m)[:,:2].sum(1)/np.linalg.norm((c-[0,14,0])[:,:2],axis=1).clip(1)>.2)&((abs(c[:,0])<118)|(c[:,2]<560)))
CF=ref(['shoes'],lambda c,m:c[:,2]>14)
SC=ref(['shoes'],lambda c,m:np.ones(len(c),bool))
sm=np.where((ta>140)&(ta<212),1.,0)*(tag[:,0]>.5);sm=np.maximum(sm,np.clip((60-np.linalg.norm((pos-[112-1.6*IN,18,596])*[1,.6 if IN else 1,1],axis=1))/25,0,1))
if g=='Girl':sm=np.maximum(sm,np.clip((75-np.linalg.norm(pos-[112,20,630],axis=1))/25,0,1))
ks=sp.diags(1-sm);INS=6+(9+IN)*np.clip((75-np.linalg.norm(pos-[92-IN,20,590],axis=1))/40,0,1);X=X1.copy();base=ks@(L@X1)
for it in range(14):
    lam=[6,6,5,4,3,3,2,2,1.5,1.5,1,1,1,1][it];nn=vn(X,F);w=np.zeros(n);C=X.copy()
    def pull(sel,r,off,wt,far,one=False):
        i=np.where(sel)[0];
        if not len(i):return
        fi,b,_=near(X[i],r[0],r[1]);c=(r[0][r[1][fi]]*b[...,None]).sum(1);m=r[2][fi];ok=((m*nn[i]).sum(1)>.3)&(np.linalg.norm(c-X[i],axis=1)<far);sd=((X[i]-c)*m).sum(1)
        o_=off[i] if isinstance(off,np.ndarray) else off
        if one:ok&=sd>-o_
        j=i[ok];C[j]=X[j]-(sd[ok]+(o_[ok] if isinstance(o_,np.ndarray) else o_))[:,None]*m[ok] ;w[j]=wt
    pull(~armv&~legv&(z<745),CT,INS,1,60,True);pull(legv&(z>330),CT,4,1,40,True)
    pull(armv|((abs(X[:,0])>78)&(z>640)&~legv),RA,0,2,45);pull(legv&(z>246)&(z<350),RL,0,2,45);pull(legv&(z>118)&(z<=246),RS,4.5,2,45);pull(legv&(z<=118),CF,7,1,60,True);pull(neckv&(z<890),RN,0,2,40)
    D=sp.diags(w+np.where(fixed,1e6,1e-3));C[fixed]=X1[fixed]
    X=splu((D+lam*L.T@L).tocsc()).solve(np.asarray(D@C+lam*L.T@base))
    base=ks@(L@X) if it in(5,9) else base
    # 면이 몰린 곳은 겉면을 따라 고르게 편다
    for _ in range(8):
        D_=L@X;nn=vn(X,F);X=X+(D_-(D_*nn).sum(1)[:,None]*nn)*(.5*np.maximum(sm,neckv*.0))[:,None]*(~fixed)[:,None]
# 좌우를 똑같게
nm=X0*[-1,1,1];mi=cKDTree(X0).query(nm)[1];mi[nb:nb+nh]=np.arange(nh)+nb+nh;mi[nb+nh:]=np.arange(nh)+nb;X=(X+X[mi]*[-1,1,1])/2
np.savez(f'fit_{g}.npz',P=X,F=F,T=tag,FS=d[g+'/FS'])
def rep(nm,sel,r,off=0):
    fi,b,_=near(X[sel],r[0],r[1]);c=(r[0][r[1][fi]]*b[...,None]).sum(1);q=np.linalg.norm(X[sel]-c,axis=1);print(g,nm,'평균',q.mean().round(2),'95%',np.percentile(q,95).round(2),'최대',q.max().round(2))
ta=(ax(X)-SH)@U;rep('팔',armv&(ta>30)&(ta<175),RA);rep('다리',legv&(X[:,2]>250)&(X[:,2]<340),RL);rep('목',neckv&(X[:,2]<880),RN)
f0,f1=fn(X0,F),fn(X,F);a,b,c=(X[F[:,i]] for i in range(3));q=2*np.sqrt(3)*np.linalg.norm(np.cross(b-a,c-a),axis=1)/(((b-a)**2).sum(1)+((c-b)**2).sum(1)+((a-c)**2).sum(1));print(g,'면 모양 평균',q.mean().round(2),'하위5%',np.percentile(q,5).round(2),'가늘음',(q<.2).sum())
