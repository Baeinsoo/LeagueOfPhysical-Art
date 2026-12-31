import sys,time,numpy as np
sys.path.insert(0,'first');sys.dont_write_bytecode=True
import player_weights as P
BI=P.BI;s=P.smoothstep
def part(g,V='0'):
    d=np.load('whole2.npz');x=d[g+'/P']/3;F=d[g+'/F'];n=len(x);z=x[:,2];ax=np.abs(x[:,0]);Q=np.c_[ax,x[:,1:]]
    t=(Q-P.SHOULDER)@P.ARM; r=np.linalg.norm(Q-P.SHOULDER-t[:,None]*P.ARM,axis=1)
    # 팔: 어깨 관절을 지나 바깥, 몸통·다리와는 팔 축까지의 거리로 가른다
    a=s(d[g+'/T'][:,0],.35,.95); a=np.where(a>0,a,0); legtag=d[g+'/T'][:,1]
    W=P.torso(x);Wn,An,fn=P.neck_part(x);k=s(z,232,240)[:,None];W=W*(1-k)+Wn*k
    A=(W>0);A[:,BI['Spine2']]|=z>180;A[:,BI['Spine1']]|=(z>160)&(z<222);A[:,BI['Spine']]|=(z>145)&(z<190);A[:,BI['Hips']]|=z<175;A[:,BI['Neck']]|=z>226
    fix=(z>274)
    for side,sg in P.SIDES:
        m=x[:,0]*sg>0; Wa,Aa,fa=P.arm_part(x,'_'+g,side,None)
        am=np.where(m,a,0)[:,None]; W=W*(1-am)+Wa*am; hot=m&(a>.98)&(t>2)
        A=np.where(hot[:,None],Aa,A); fix|=hot&fa&(t>50)
        near=m&~hot&(z>(168 if V in 'CDE' else 178))&(ax>12)
        for b,q in(('Shoulder',near&(z>186)),('ArmHalf',near&(z>dict(zip('0ABCDE',(0,190,198,0,0,0)))[V])&(np.linalg.norm(Q-P.SHOULDER,axis=1)<(48 if V in 'CDE' else 36))),('Arm',near&((V in'0CDE')|(a>0))&(np.linalg.norm(Q-P.SHOULDER,axis=1)<27))):A[:,BI[side+b]]|=q
        soft=m&hot&(t<24);A[soft,BI['Spine1']]=True;A[soft,BI['Spine2']]=True
    L=s(-z,-158,-126)*np.where(z<118,1,s(ax,0,12))*(a<=0)
    Wl,Al,fl=P.leg_part(x,'shoes');low=z<122
    W=W*(1-L)[:,None]+Wl*L[:,None]; lg=(a<=0)&(z<170)
    for side,sg in P.SIDES:
        m=lg&(x[:,0]*sg>0);A[m,BI[side+'UpLeg']]=True
    A=np.where((lg&low)[:,None],Al,A);A[lg&(z>104),BI['Hips']]=True;fix|=lg&fl
    A|=W>1e-9;W=np.where(W<1e-9,0,W);W/=W.sum(1,keepdims=True);u=np.ones(n,bool)
    return dict(x=x,F=F,W=W,A=A,fix=fix,keep=u,all=x,back=np.arange(n))
def report(g,W):
    d=np.load('whole2.npz');X=d[g+'/P']/3000;F=d[g+'/F'];e=P.edges(F);l=np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1);e=e[l>8e-4];l=l[l>8e-4];R=[]
    for p,t in P.POSES.items():
        q=P.pose_points(X,W,t);v=np.linalg.norm(q[e[:,0]]-q[e[:,1]],axis=1)/l;i=v.argmax();R.append((round(float(v[i]),2),p,(X[e[i]].mean(0)*3000).round().astype(int).tolist(),int((v>2).sum())))
    for k in'cp':print(g,k,sorted([r for r in R if r[1][0]==k],reverse=True)[:6],flush=True)
if __name__=='__main__':
    g=sys.argv[1];V=sys.argv[2];b=time.time();out,e=P.solve({'body':part(g,V)},[],*P.training(),smooth={'0':.03,'C':.25,'D':.07,'E':.13}.get(V,.08));print(g,e,round(time.time()-b),'초');np.savez('v_'+g+V+'.npz',W=out['body']);report(g,out['body'])
