# 표정 9칸을 옛 얼굴에 얹은 모습(정면) -> n9_{g}.npz (9,H,W,3), al(9,H,W), ok
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from seg import S
for g in('Boy','Girl'):
    h=np.load(f'h_{g}.npz');o=np.load(f'o_{g}.npz');V=h['V']*3000;T=h['T'];ft,X,Z=o['ft'],o['X'],o['Z'];XX,ZZ=np.meshgrid(X,Z)
    q=np.stack([XX,o['y'],ZZ],-1);a,b,c=[V[T[ft]][...,i,:] for i in range(3)];n=np.cross(b-a,c-a);nn=(n*n).sum(-1);w1=(np.cross(c-b,q-b)*n).sum(-1)/nn;w2=(np.cross(a-c,q-c)*n).sum(-1)/nn;W=np.stack([w1,w2,1-w1-w2],-1)
    uv=(h['uv'][ft]*W[...,None]).sum(-2);ok=ft>=0;uv=np.where(ok[...,None],uv,0);hd=np.asarray(Image.open(S+f'Textures/Player_Head_{g}.png').convert('RGB')).astype(float);H=len(hd)
    col=np.stack([nd.map_coordinates(hd[...,k],[(1-uv[...,1])*H-.5,uv[...,0]*H-.5],order=1,mode='nearest') for k in range(3)],-1)
    fu=XX/480+.5;fv=ZZ/480-1.53125;F=np.asarray(Image.open(S+f'Textures/Player_Face_{g}.png').convert('RGBA')).astype(float);ins=(fu>0)&(fu<1)&(fv>0)&(fv<1);out=[];A=[]
    for r in range(3):
        for k in range(3):
            sx,sy=(np.clip(fu,0,1)+k)/3*2048-.5,(1-np.clip(fv,0,1)+r)/3*2048-.5;f=np.stack([nd.map_coordinates(F[...,i],[sy,sx],order=1) for i in range(4)],-1);al=f[...,3:]/255*ins[...,None];out.append(col*(1-al)+f[...,:3]*al);A.append(al[...,0])
    np.savez(f'n9_{g}.npz',im=np.array(out,np.float32),al=np.array(A,np.float32),ok=ok,col=col,X=X,Z=Z);print(g,out[0].shape,X[[0,-1]],Z[[0,-1]])
    m=(Z<1130)&(Z>740);k=(abs(X)<215);s=[Image.fromarray(np.uint8(np.where(ok[...,None],i,160)[m][:,k].clip(0,255))) for i in out];w,hh=s[0].size;sh=Image.new('RGB',(w*3,hh*3));[sh.paste(i,((j%3)*w,(j//3)*hh)) for j,i in enumerate(s)];sh.save(f'n9_{g}.png');print(sh.size)
