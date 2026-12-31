import json,numpy as np
def J(p):
    j=json.load(open(p));W=np.array(j['world']);return {b['name']:((W@np.array(b['matrix']))[:3,3]*3000) for b in j['bones']}
O=J('../../../Archive~/2026-12-original/Source~/player_skeleton.json');N=J('first/player_skeleton.json')
if __name__=='__main__':
    for k in O:
        if not k.startswith('Right') and 'Girl' not in k:print(k,O[k].round(),N[k].round())
    import whole2 as w
    from scipy.spatial import cKDTree
    m=w.d;H=w.HP
    for g in('Boy','Girl'):
        q=m[f'armL_{g}/P']*3000;T=cKDTree(q);h=H.copy();s=1;R=np.eye(3)
        a=np.r_[O['Left_Hand']];X=H[(H-w.B0.SH)@w.B0.U>200]
        s,R,t=1.,np.eye(3),np.zeros(3)
        for _ in range(60):
            Y=s*X@R.T+t;d,i=T.query(Y);k=d<np.percentile(d,90);A,B=X[k],q[i[k]];ca,cb=A.mean(0),B.mean(0);u,S,v=np.linalg.svd((B-cb).T@(A-ca));R=u@v;s=S.sum()/((A-ca)**2).sum();t=cb-s*R@ca
        print(g,'손 크기',round(s,3),'오차 평균/최대',d.mean().round(2),d.max().round(2),R.round(3).tolist(),t.round(1))
