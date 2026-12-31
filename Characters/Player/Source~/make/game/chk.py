import sys,numpy as np
sys.path.insert(0,'../body');import bw3
P=bw3.P;BI=P.BI;m=np.load(sys.argv[1] if len(sys.argv)>1 else 'out/player_mesh.npz');W=P.load(sys.argv[2] if len(sys.argv)>2 else 'out/player_weights.npz')
L=[i for n,i in BI.items() if n.startswith('Left_')];R=[i for n,i in BI.items() if n.startswith('Right')]
S=P.SHOULDER;A=P.ARM
for g in('Boy','Girl'):
    k=f'body_{g}';X=m[k+'/P']*1000;w=W[k];F=m[k+'/F'][~m[k+'/covered']];vis=np.unique(F);b=(w[:,L].sum(1)>0)&(w[:,R].sum(1)>0);b&=np.isin(np.arange(len(X)),vis);print(g,'양쪽 뼈를 쓰는 점',b.sum(),'|x| 최대(mm,게임)',(abs(X[b,0]).max()*3).round(1) if b.any() else 0,'')
    # 윗옷 밖으로
    V,T=m[f'top_{g}/P']*1000,m[f'top_{g}/F'];Q=X*[1,1,1];f,B,d=P.nearest(X,V,T)
    un=lambda v:(lambda c:c/np.linalg.norm(c,axis=1,keepdims=True).clip(1e-12))(np.cross(v[T[:,1]]-v[T[:,0]],v[T[:,2]]-v[T[:,0]]))
    dep=lambda q,v:((q-(B[...,None]*v[T[f]]).sum(1))*un(v)[f]).sum(1)
    h=dep(X,V);ax=np.c_[abs(X[:,0]),X[:,1:]];into=(ax-S)@A;r=np.linalg.norm(ax-S-into[:,None]*A,axis=1);arm=(into>5)&(r<13.2+.17*into)
    u=(d<6)&(h<-.2)&(h<-.6*d)&np.isin(np.arange(len(X)),vis)&(~arm if g=='Boy' else True);bad=np.zeros(len(X))
    for p,t in P.POSES.items():
        if p[0]!='c':continue
        e=dep(P.pose_points(X/1000,w,t)*1000,P.pose_points(V/1000,W[f'top_{g}'],t)*1000)*3;bad=np.where(u,np.maximum(bad,e),bad)
    i=np.argsort(-bad)[:400];i=i[bad[i]>8];print('  옷 밖 8mm 넘는 점',len(i),'/',u.sum(),[( (X[j]*3).round().astype(int).tolist(),round(bad[j]),round(into[j]*3),round(r[j]*3)) for j in i[::max(1,len(i)//12)]])
