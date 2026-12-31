# 줄인 부위들을 게임 원본 자료 꼴로 묶는다 → out/player_mesh.npz, out/player_weights.npz
import sys,os,numpy as np
sys.path.insert(0,'../body');import bw3
P=bw3.P;BI=P.BI;OLD=dict(np.load('../../../Archive~/2026-12-original/Source~/player_mesh.npz'));HW=P.load('../../../Archive~/2026-12-original/Source~/player_weights.npz');os.makedirs('out',exist_ok=True)
def vn(X,F):
    m=np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]);N=np.zeros_like(X);[np.add.at(N,F[:,i],m) for i in range(3)];return N/np.linalg.norm(N,axis=1)[:,None].clip(1e-12)
def fn(X,F):m=np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]);return m/np.linalg.norm(m,axis=1)[:,None].clip(1e-12)
from scipy.spatial import cKDTree
def corner(X,F,V,T,val,k=40):
    """새 면의 꼭짓점마다, 같은 쪽을 보는 원래 면 중 가장 가까운 곳의 값(꼭짓점별 val)을 옮긴다."""
    A=fn(V,T);tr=cKDTree(V[T].mean(1));n=fn(X,F);out=np.zeros((len(F),3,val.shape[-1]))
    c=X[F].mean(1)
    for j in range(3):
        q=X[F[:,j]]*.98+c*.02;_,i=tr.query(q,k);t=V[T[i]];b=P.closest(q[:,None].repeat(k,1),t[:,:,0],t[:,:,1],t[:,:,2]);d=np.linalg.norm((b[...,None]*t).sum(2)-q[:,None],axis=-1)+np.where((A[i]*n[:,None]).sum(-1)>.35,0,50);m=d.argmin(1);r=np.arange(len(F));out[:,j]=(val[i[r,m]]*b[r,m][...,None]).sum(1)
    return out
mesh={};wt={}
LR=[[i for n,i in BI.items() if n.startswith(q)] for q in('Left_','Right')]
def put(k,X,F,U,N,W,**more):
    bad=(W[:,LR[0]].sum(1)>0)&(W[:,LR[1]].sum(1)>0);bad.any() and print('!! 양쪽 뼈를 쓰는 점',k,bad.sum(),X[bad][:4].round().tolist())
    N=N/np.linalg.norm(N,axis=-1,keepdims=True).clip(1e-9);use=np.where(W.any(0))[0];mesh.update({k+'/P':(X/3000).astype(np.float32),k+'/F':F.astype(np.int32),k+'/UVMap':U.astype(np.float32),k+'/N':N.astype(np.float32)});mesh.update({k+'/'+a:b for a,b in more.items()});wt[k+'/W']=W[:,use].astype(np.float32);wt[k+'/names']=np.array([P.BONES[i] for i in use])
tri=0
for g in('Boy','Girl'):
    d=np.load(f'dec_{g}.npz');tot=0
    for n in('top','shorts','socks','shoes','goggles'):
        k=f'{n}_{g}'
        if n+'/P' not in d:continue
        X,F=d[n+'/P'],d[n+'/F'];V,T=OLD[k+'/P']*3000,OLD[k+'/F'];i,b,_=P.nearest(X,V,T);W=P.four((HW[k][T[i]]*b[...,None]).sum(1))
        if n=='shorts':  # 한가운데 점이 줄면서 섞인 반대쪽 다리 몫은 골반이 가진다
            for B_,m in((BI['RightUpLeg'],X[:,0]>-.5),(BI['Left_UpLeg'],X[:,0]<.5)):W[:,BI['Hips']]+=np.where(m,W[:,B_],0);W[:,B_]=np.where(m,0,W[:,B_])
        put(k,X,F,d[n+'/UV'],corner(X,F,V,T,OLD[k+'/N']),W);tot+=len(F)
    k=f'head_{g}';oV,oT=OLD[k+'/P']*3000,OLD[k+'/F']
    X,F=d['hair/P'],d['hair/F'];_,i=cKDTree(oV).query(X);W=HW[k][i]
    e=np.load(f'../body/e2_{g}.npz');q,inv=np.unique(e['V'].round(3),axis=0,return_inverse=True);eT=inv.ravel()[e['T']];sm=vn(q,eT)[eT]
    # 결은 원래 머리에서. 묻히는 가장자리(모양이 바뀐 곳)는 새로 잰다
    N=corner(X,F,oV,oT,OLD[k+'/N']);far=cKDTree(oV).query(X)[0][F]>1.5;N2=corner(X,F,q,eT,sm);N=np.where(far[...,None],N2,N);put(f'hair_{g}',X,F,d['hair/UV'],N,W);tot+=len(F)
    # 대머리 + 귀(소년 귀를 같이 쓴다)
    X,F=d['head/P'],d['head/F'];p=np.load(f'../bald/p_{g}.npz');N=corner(X,F,p['S'],p['F'],vn(p['S'],p['F'])[p['F']]);e0=np.load('../bald/p_Boy.npz');q=e0['ear'];bv=e0['V']*[-1,1,1];q=q[bv[q].mean(1)[:,0]>0][:,::-1];bv=bv-([5,0,0] if g=='Boy' else [11,16,0])
    us,qq=np.unique(q,return_inverse=True);ev=bv[us];ef=qq.reshape(-1,3);en=vn(ev,ef);L=[(X,F,N)]
    for s in(1,-1):f=ef if s>0 else ef[:,::-1];v=ev*[s,1,1];L.append((v,f,(en*[s,1,1])[f]))
    o=0;Xs,Fs,Ns=[],[],[]
    for v,f,nn in L:Xs.append(v);Fs.append(f+o);Ns.append(nn);o+=len(v)
    X,F,N=np.vstack(Xs),np.vstack(Fs),np.concatenate(Ns);c=X[F];U=np.stack([(c[...,0]+225)/450,(c[...,2]-740)/500],-1);ear=np.arange(len(F))>=len(L[0][1]);back=(c.mean(1)[:,1]>20)|ear
    side=(c[...,0].mean(1)>=0);U[back]=np.where(side[back][:,None,None],[.985,.45],[.015,.45]) if 1 else U[back]
    face=np.stack([c[...,0]/480+.5,c[...,2]/480-1.53125],-1);face[back]=[-1,10];W=np.zeros((len(X),len(P.BONES)));W[:,BI['Head']]=1;put(k,X,F,U,N,W,Face=face.astype(np.float32));tot+=len(F)
    b=np.load(f'body_{g}.npz');X,F=b['P'],b['F'];f0=np.load(f'../body/fit_{g}.npz');i=cKDTree(f0['P']).query(X)[1];N=vn(f0['P'],f0['F'])[i][F]
    V=[];T=[];C=[];o=0
    for n in('armL','armR','legL','legR'):q=f'{n}_{g}';V.append(OLD[q+'/P']*3000);T.append(OLD[q+'/F']+o);C.append(OLD[q+'/UVMap'][...,:1]);o+=len(V[-1])
    V,T,C=np.vstack(V),np.vstack(T),np.concatenate(C);u=corner(X,F,V,T,C);i,_,dd=P.nearest(X,V,T);u=np.where((dd[F]<6)[...,None],u,.49);U=np.concatenate([u,np.full_like(u,.5)],-1)
    put(f'body_{g}',X,F,U,N,b['W'],covered=b['hid']);vis=(~b['hid']).sum();tot+=vis;print(g,'게임에 들어가는 면',tot,'몸',vis,'귀',2*len(ef),'머리',len(L[0][1]))
np.savez_compressed('out/player_mesh.npz',**mesh);np.savez_compressed('out/player_weights.npz',**wt)
