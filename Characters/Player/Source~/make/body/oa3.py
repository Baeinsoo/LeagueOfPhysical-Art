# 맞춘 몸 + 원본 옷·신발(가중치도 원본) + 분리한 머리·헤어. 뼈대와 동작은 게임 원본.
import sys,numpy as np,bw3
P=bw3.P;BI=P.BI;N=sys.argv[1].split(',');HW=P.load(P.WEIGHTS);out={}
for g in('Boy','Girl'):
    d=np.load(f'fit_{g}.npz');parts={'body':(d['P'],d['F'],None,np.load(f'r_{g}E2.npz')['W'])}
    for n in('top','shorts','socks','shoes'):k=f'{n}_{g}';parts[n]=(P.MESH[k+'/P']*3000,P.MESH[k+'/F'],P.MESH[k+'/UVMap'],HW[k])
    p=np.load(f'../bald/p_{g}.npz');S,Fh=p['S'],p['F'];U=np.stack([(S[:,0]+225)/450,(S[:,2]-740)/500],1);fr=S[Fh].mean(1)[:,1]<20
    e0=np.load('../bald/p_Boy.npz');q=e0['ear'];bv=e0['V']*[-1,1,1];q=q[bv[q].mean(1)[:,0]>0][:,::-1];bv=bv-([5,0,0] if g=='Boy' else [11,16,0]);ev=np.load(f'e2_{g}.npz')
    H={'face':(S,Fh[fr],U[Fh[fr]]),'skull':(S,Fh[~fr],None),'earL':(bv,q,None),'earR':(bv*[-1,1,1],q[:,::-1],None),'hair':(ev['V'],ev['T'],ev['uv'])}
    for n,(v,f,uv) in H.items():
        us,i=np.unique(f,return_inverse=True);w=np.zeros((len(us),len(BI)));w[:,BI['Head']]=1;parts[n]=(v[us],i.reshape(-1,3),uv,w)
    for n,(v,f,uv,w) in parts.items():
        out[f'{g}/{n}/F']=f
        if uv is not None:out[f'{g}/{n}/UV']=uv
        for a in N:out[f'{g}/{n}/{a}']=v if a=='rest' else P.pose_points(v/3000,w,P.POSES[a])*3000
out['names']=np.array(N)
np.savez('all3.npz',**out)
