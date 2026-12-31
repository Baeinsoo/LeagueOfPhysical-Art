# 살 면마다 표를 모은다: 같은 광선에서 지금 게임도 살이면 좋음, 지금 게임은 옷·빈 곳인데 살이 보이면 나쁨
import sys,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector as Vc
g,k=sys.argv[sys.argv.index('--')+1:][:2];D3=np.load('all3.npz');DO=np.load('allo.npz');names=[str(x) for x in D3['names']]
C=['top','shorts','socks','shoes'];nf=len(D3[f'{g}/body/F']);good=np.zeros(nf);bad=np.zeros(nf)
def tree(d,parts,a):
    vs=[];fs=[];kind=[];o=0
    for n in parts:v=d[f'{g}/{n}/{a}'];f=d[f'{g}/{n}/F'];vs.append(v);fs.append(f+o);kind+=[2 if n in C else(3 if n=='head' else 1)]*len(f);o+=len(v)
    return BVHTree.FromPolygons(np.concatenate(vs).tolist(),np.concatenate(fs).tolist()),kind
hd=DO
for a in names[int(k)::4]:
    # 머리는 둘 다 지금 게임 머리로 가린다
    v=[D3[f'{g}/body/{a}']];f=[D3[f'{g}/body/F']];kd=[1]*nf;o=len(v[0])
    for n in C+['head']:q=DO[f'{g}/{n}/{a}'];h=DO[f'{g}/{n}/F'];v.append(q);f.append(h+o);kd+=[2 if n in C else 3]*len(h);o+=len(q)
    tn=BVHTree.FromPolygons(np.concatenate(v).tolist(),np.concatenate(f).tolist());to,ko=tree(DO,['armL','armR','legL','legR','neck','top','shorts','socks','shoes','head'],a)
    c=(DO[f'{g}/top/{a}'].mean(0)+DO[f'{g}/shoes/{a}'].mean(0))/2
    for an,el in [(x,0) for x in range(0,360,45)]+[(20,.6),(200,.6),(110,-.5),(290,-.5)]:
        r=np.radians(an);D=np.array([np.sin(r)*np.cos(el),np.cos(r)*np.cos(el),-np.sin(el)]);X=np.array([np.cos(r),-np.sin(r),0]);Y=np.cross(X,D);d=Vc(D)
        for u in np.arange(-330,331,8.):
            for w in np.arange(-330,331,8.):
                p=Vc(c-D*2000+X*u+Y*w);h=tn.ray_cast(p,d)
                if h[0] is None or kd[h[2]]!=1:continue
                q=to.ray_cast(p,d);z=ko[q[2]] if q[0] is not None else 0
                if z==2 and q[1].dot(d)>0:z=1          # 소매 구멍으로 옷 안쪽이 보이던 자리 — 거기는 살이 있어야 맞다
                if z==1:good[h[2]]+=1
                elif z==3:pass
                elif z==0:                                  # 외곽선 한두 mm 차이는 세지 않는다
                    if to.find_nearest(h[0])[3]>3:bad[h[2]]+=1
                elif h[3]<q[3]-1.5:bad[h[2]]+=1
np.savez(f'vote_{g}_{k}.npz',good=good,bad=bad);print('RES',g,k,int(good.sum()),int(bad.sum()))
