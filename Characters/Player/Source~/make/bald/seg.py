import numpy as np,colorsys
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
S='../../../Archive~/2026-12-original/';z=np.load(S+'Source~/player_mesh.npz')
def head(g):
    P=z[f'head_{g}/P'];F=z[f'head_{g}/F'];uv=z[f'head_{g}/UVMap'];key=np.round(P*1e6).astype(np.int64);U,ix,inv=np.unique(key,axis=0,return_index=True,return_inverse=True);V=P[ix];T=inv.ravel()[F]
    im=np.asarray(Image.open(S+f'Textures/Player_Head_{g}.png').convert('RGB')).astype(float);h,w=im.shape[:2]
    B=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]]);q=np.einsum('bk,fkc->fbc',B,uv);c=im[np.clip(((1-q[...,1])*h).astype(int),0,h-1),np.clip((q[...,0]*w).astype(int),0,w-1)].mean(1)
    return V,T,uv,z[f'head_{g}/N'],z[f'head_{g}/Face'],c
def skin(g,c):
    r,gg,b=c.T
    return (r>b+25)&(r>150) if g=='Boy' else (r>205)&(gg>150)&(b>110)
if __name__=='__main__':
    for g in('Boy','Girl'):
        V,T,uv,N,f,c=head(g);s=skin(g,c);E=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1);u,n=np.unique(E,axis=0,return_counts=True)
        _,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(len(V),)*2));cc=np.bincount(l[T[:,0]])
        print(g,'점',len(V),'면',len(T),'열린 변',(n==1).sum(),'3면 변',(n>2).sum(),'덩어리',sorted(cc)[::-1][:8],'살색 면',s.sum());print('  범위mm',(V.min(0)*3000).round(),(V.max(0)*3000).round(),'살 범위',(V[T[s]].reshape(-1,3).min(0)*3000).round(),(V[T[s]].reshape(-1,3).max(0)*3000).round())
        Fi=(f>0).all((1,2))&(f<1).all((1,2));print('  얼굴그림 칸 면',Fi.sum(),'그중 살색',(Fi&s).sum())
        np.savez(f'h_{g}.npz',V=V,T=T,uv=uv,N=N,face=f,c=c,s=s)
