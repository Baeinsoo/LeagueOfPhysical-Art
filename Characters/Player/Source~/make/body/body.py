"""선수 기본 몸. 점 구성은 소년·소녀가 같고 모양 숫자만 다르다. 단위 mm(게임 크기), +x 왼쪽, -y 앞, +z 위."""
import numpy as np, sys
SH=np.array([108,22,659.]);EL=np.array([172.5,25,584.]);WR=np.array([236,22,508.])
HIP=np.array([79,9,444.]);KN=np.array([86,12,291.]);AN=np.array([95,24,108.])
U=(WR-SH)/np.linalg.norm(WR-SH)
PARAM=dict(
 Boy=dict(
  # z, 반폭x, 반폭y, 중심y
  torso=[(384,60,54,15),(400,92,72,15),(425,112,84,15),(455,118,89,14),(485,116,89,13),(515,109,87,12),(550,101,85,11),(590,96,83,11),(630,96,81,13),(660,94,75,15),(685,88,65,17),(705,76,57,18),(722,63,51,18),(742,52.5,46.5,17),(770,45.5,43,16),(890,42,41,14)],
  arm=[(-60,28),(-30,31),(0,35),(25,38),(45,40.5),(75,41),(100,39.5),(160,38.5),(200,38)],
  leg=[(490,22,26,13),(465,40,48,13),(440,53,59,14),(400,57,63,16),(360,58.5,64.5,18),(320,58,63.5,20),(260,55.5,61,22),(200,50,55,23),(150,44,48,24),(100,38,42,25),(60,36,40,25)],blend=44),
 Girl=dict(
  torso=[(384,58,52,13),(400,90,72,13),(425,110,83,13),(455,114,87,12),(485,111,85,11),(515,105,82,10),(550,98,79,10),(590,92,76,10),(630,89,73,12),(660,84,67,14),(685,78,58,16),(705,65,50,17),(722,53,44,18),(742,43.5,39,19),(770,36.5,34.5,21),(890,32,32,30)],
  arm=[(-60,28),(-30,33),(0,35),(25,34.5),(45,33),(75,31),(100,30.5),(130,32),(160,33.5),(200,35)],
  leg=[(490,20,24,11),(465,38,46,12),(440,50,57,13),(400,54,60,16),(360,54.5,60,18),(320,53,58.5,20),(260,49.5,54.5,22),(200,45,49,23),(150,40,44,24),(100,35,39,25),(60,34,38,25)],blend=36))
def smin(a,b,k):
    h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def curve(tab,z,j):
    from scipy.interpolate import PchipInterpolator
    t=np.array(sorted(tab)); return PchipInterpolator(t[:,0],t[:,j])(np.clip(z,t[0,0],t[-1,0]))
def ell(x,y,a,b):
    r=np.sqrt((x/a)**2+(y/b)**2); g=np.sqrt((x/a**2)**2+(y/b**2)**2)+1e-9
    return np.where(r<.05,-np.minimum(a,b),r*(r-1)/g)
def torso(X,p):
    z=X[:,2]; T=p['torso']; d=ell(X[:,0],X[:,1]-curve(T,z,3),curve(T,z,1),curve(T,z,2))
    return np.maximum(d,np.maximum(T[0][0]-z,z-T[-1][0]-60))
def limb_arm(X,p):
    t=(X-SH)@U; tc=np.clip(t,-60,240); q=X-SH-tc[:,None]*U; return np.linalg.norm(q,axis=1)-curve(p['arm'],tc,1)
def legc(z): return np.interp(z,[108,291,444],[95,86,79])
def limb_leg(X,p):
    z=X[:,2]; L=p['leg']; d=ell(X[:,0]-legc(z),X[:,1]-curve(L,z,3),curve(L,z,1),curve(L,z,2)); return np.maximum(d,np.maximum(z-490,50-z))
def foot(X,p):
    """발: 뒤꿈치·발등·납작한 발바닥이 있고 앞이 도톰하다(발가락 없음). 신발 속에 들어간다."""
    k=p['leg'][-1][1]/36
    ball=lambda c,r:ell(X[:,0]-c[0],np.sqrt((X[:,1]-c[1])**2+((X[:,2]-c[2])*r[1]/r[2])**2),r[0]*k,r[1])
    heel=ball((95,44,34),(33,33,32)); arch=ball((96,2,38),(33,52,34)); toe=ball((101,-56,31),(44,48,29))
    d=smin(smin(heel,arch,18),toe,26)
    return -smin(-d,X[:,2]-5,5)
def sdf(X,p):
    X=X*[1,1,1]; X=X.copy(); X[:,0]=np.abs(X[:,0])
    k=p['blend']; l=smin(limb_leg(X,p),foot(X,p),36)
    d=smin(torso(X,p),limb_arm(X,p),k)
    # 두 다리는 서로 붙지 않게 몸통하고만 섞는다
    return smin(d,l,34)
def grad(X,p,h=.5):
    return np.stack([(sdf(X+h*e,p)-sdf(X-h*e,p))/(2*h) for e in np.eye(3)],1)
def project(X,p,n=6):
    for _ in range(n):
        g=grad(X,p); s=(g**2).sum(1); X=X-np.clip(sdf(X,p)/np.maximum(s,.2),-12,12)[:,None]*g
    return X
def ray(o,d,p,far=200,lost=52.):
    """안쪽 점 o에서 d 방향으로 나가 처음 만나는 겉면. 몸통 속으로 들어가 못 나오면 lost만큼만 간다(뒤에서 고르게 편다)."""
    o=np.broadcast_to(o,d.shape); ts=np.linspace(0,far,51); n=len(d)
    v=sdf((o[:,None]+d[:,None]*ts[None,:,None]).reshape(-1,3),p).reshape(n,-1)
    c=(v[:,:-1]<=0)&(v[:,1:]>0); k=c.argmax(1); lo,hi=ts[k],ts[k+1]
    for _ in range(12):
        m=(lo+hi)/2; w=sdf(o+d*m[:,None],p)>0; hi=np.where(w,m,hi); lo=np.where(w,lo,m)
    t=np.where(c.any(1),(lo+hi)/2,lost); return o+d*np.minimum(t,95 if lost else far)[:,None]

# ── 뼈대 격자(왼쪽 절반) ──
H=12           # 앞 가운데→옆→뒤 가운데 칸 수
C0,C1=4,8      # 팔 구멍이 차지하는 칸
def cage(p):
    V=[];Fq=[];key={}
    def add(P,k): key[k]=len(V); V.append(np.array(P,float)); return key[k]
    ang=np.linspace(0,np.pi,H+1); D=np.stack([np.sin(ang),-np.cos(ang),0*ang],1)
    rows=[418,446,474,502,528,554,580,600]        # 겨드랑이 아래까지
    hole=[622,644,666,686]                         # 팔 구멍 높이(위 끝은 어깨 위)
    neck=[(712,None),(732,None),(762,None),(815,None),(880,None)]
    T=lambda z:np.array([0,curve(p['torso'],np.array([z]),3)[0],z])
    for r,z in enumerate(rows):
        # 팔이 섞이지 않은 몸통 둘레
        q=ray(T(z),D,dict(p,arm=[(-30,1),(200,1)]) if 0 else p)
        for i in range(H+1): add(q[i],('t',r,i))
    R=len(rows)-1
    for r,z in enumerate(hole):
        for i in range(H+1):
            if C0<i<C1 and r<len(hole)-1: continue
            o=T(z); q=ray(o,D[i:i+1],dict(p,arm=[(-30,1),(200,1)]))[0]
            if C0<=i<=C1:                         # 팔 구멍 테두리: 어깨 관절 둘레 고리
                pass
            add(q,('t',R+1+r,i))
    top=R+len(hole)
    for r,(z,_) in enumerate(neck):
        q=ray(T(z),D,p)
        for i in range(H+1): add(q[i],('t',top+1+r,i))
    last=top+len(neck)
    for r in range(last):
        for i in range(H):
            if R<=r<top and C0<=i<C1: continue
            Fq.append([key['t',r,i],key['t',r,i+1],key['t',r+1,i+1],key['t',r+1,i]])
    # 팔 고리: 앞 아래에서 시작해 아래→뒤→위→앞
    n=C1-C0; ringk=[('t',R,i) for i in range(C0,C1)]+[('t',r,C1) for r in range(R,top)]+[('t',top,i) for i in range(C1,C0,-1)]+[('t',r,C0) for r in range(top,R,-1)]
    ring=[key[k] for k in ringk]; m=len(ring)
    e2=np.cross(U,[0,1,0]); e2/=np.linalg.norm(e2)                     # 팔 단면의 두 축: 앞뒤 y, 위아래 e2
    if e2[2]>0: e2=-e2                                                   # e2 = 팔 아래쪽
    e1=np.array([0,1.,0])
    ph=np.array([-np.pi/4+j*2*np.pi/m for j in range(m)])              # 0 = 아래, +90도 = 뒤
    AD=np.cos(ph)[:,None]*e2+np.sin(ph)[:,None]*e1
    ts=[8,28,48,64,78,91,99,107,120,136,152,166]
    prev=ring
    for s,t in enumerate(ts):
        o=SH+U*t; q=ray(o,AD,p); cur=[add(q[j],('a',s,j)) for j in range(m)]
        for j in range(m): Fq.append([prev[j],prev[(j+1)%m],cur[(j+1)%m],cur[j]][::-1])
        prev=cur
    # 다리: 몸통 맨 아래 반 고리 + 가랑이 가운데 줄
    cr=[]; y0,y1=V[key['t',0,0]][1],V[key['t',0,H]][1]
    for j in range(1,4):
        y=y0+(y1-y0)*j/4; z=386+ (abs(j-2))*6
        cr.append(add([0,y,z],('c',j)))
    lr=[key['t',0,i] for i in range(H+1)]+cr[::-1]; m2=len(lr)
    # 둘레 방향: 앞(0) → 바깥 → 뒤 → 안쪽
    ph=np.array([2*np.pi*(j)/m2 for j in range(m2)])
    ph=np.where(np.arange(m2)<=H,np.arange(m2)*(1.5*np.pi/H)-np.pi/4*0,0)
    ph=np.interp(np.arange(m2+1),[0,H,m2],[-.25*np.pi*.8,np.pi+.25*np.pi*.8,2*np.pi-.25*np.pi*.8])[:m2]
    prev=lr
    lz=[376,350,326,308,294,280,262,238,210,180,150,122,100]
    for s,z in enumerate(lz):
        o=np.array([legc(z),curve(p['leg'],np.array([z]),3)[0],z]); d=np.stack([np.sin(ph),-np.cos(ph),0*ph],1)
        q=ray(o,d,p); cur=[add(q[j],('l',s,j)) for j in range(m2)]
        for j in range(m2): Fq.append([prev[(j+1)%m2],prev[j],cur[j],cur[(j+1)%m2]][::-1] if 0 else [prev[j],prev[(j+1)%m2],cur[(j+1)%m2],cur[j]][::-1])
        prev=cur
    # 발: 고리 면을 앞으로 90도 돌리며 발끝까지
    for s,(oy,oz,a) in enumerate([(24,82,12),(20,68,28),(12,54,48),(-6,43,70),(-32,35,86),(-60,31,90)]):
        a=np.radians(a); f=np.array([0,-np.cos(a),0-0*np.sin(a)]); fr=np.array([0,-np.cos(a),np.sin(a)])
        o=np.array([97+(-oy)*.05,oy,oz]); d=np.sin(ph)[:,None]*[1,0,0]+np.cos(ph)[:,None]*fr
        q=ray(o,d,p); cur=[add(q[j],('f',s,j)) for j in range(m2)]
        for j in range(m2): Fq.append([prev[j],prev[(j+1)%m2],cur[(j+1)%m2],cur[j]][::-1])
        prev=cur
    # 발끝 마개 4x4
    c=[V[i] for i in prev]; n4=4; G={}
    order=prev
    for j in range(16):
        s,k=divmod(j,4); G[[(k,0),(4,k),(4-k,4),(0,4-k)][s]]=order[(j+14)%16]
    cen=np.mean(c,0)+[0,-26,0]
    for a in range(1,4):
        for b in range(1,4):
            e=(V[G[0,b]]*(4-a)+V[G[4,b]]*a+V[G[a,0]]*(4-b)+V[G[a,4]]*b)/8
            G[a,b]=add(e+[0,-42 if (a,b)==(2,2) else -34,0],('e',a,b))
    for a in range(4):
        for b in range(4): Fq.append([G[a,b],G[a+1,b],G[a+1,b+1],G[a,b+1]])
    return np.array(V),np.array(Fq),key
def mirror(V,F,key):
    mid=np.abs(V[:,0])<1e-3
    for k,i in key.items():
        if (k[0]=='t' and k[2] in(0,H)) or k[0]=='c': mid[i]=True; V[i,0]=0
    idx=np.where(mid,np.arange(len(V)),0); n=len(V); new=np.where(~mid)[0]; idx[new]=n+np.arange(len(new))
    return np.vstack([V,V[new]*[-1,1,1]]),np.vstack([F,idx[F][:,::-1]]),idx
def orient(V,F):
    """이웃끼리 면 방향을 맞추고 바깥을 보게"""
    from collections import defaultdict,deque
    E=defaultdict(list)
    for f,q in enumerate(F):
        for a,b in zip(q,np.roll(q,-1)): E[min(a,b),max(a,b)].append((f,a<b))
    flip=np.full(len(F),-1);flip[0]=0;Q=deque([0]);nb=defaultdict(list)
    for v in E.values():
        assert len(v)<=2,v
        if len(v)==2: (f,s),(g,t)=v; nb[f].append((g,s==t));nb[g].append((f,s==t))
    while Q:
        f=Q.popleft()
        for g,bad in nb[f]:
            w=flip[f]^int(bad)
            if flip[g]<0: flip[g]=w;Q.append(g)
            else: assert flip[g]==w
    assert (flip>=0).all()
    F=np.where(flip[:,None]==1,F[:,::-1],F); T=V[F]; vol=np.einsum('ij,ij->',T[:,0],np.cross(T[:,1],T[:,2])+np.cross(T[:,2],T[:,3]))
    return F if vol>0 else F[:,::-1]
def relax(V,F,p,sel,n=30,w=.5):
    E=np.unique(np.sort(np.vstack([F[:,[i,(i+1)%4]] for i in range(4)]),1),axis=0)
    x0=np.abs(V[:,0])<1e-6; y=V[:,1].copy()
    for _ in range(n):
        S=np.zeros_like(V);c=np.zeros(len(V))
        for a,b in((0,1),(1,0)): np.add.at(S,E[:,a],V[E[:,b]]);np.add.at(c,E[:,a],1)
        N=V+(S/c[:,None]-V)*w*sel[:,None]; N[x0,0]=0; Q=project(N,p,3); Q[x0,0]=0
        V=np.where((sel>0)[:,None],Q,V)
    return V
def even(V,F,p,sel,L,n):
    E=np.unique(np.sort(np.vstack([F[:,[i,(i+1)%4]] for i in range(4)]),1),axis=0);x0=np.abs(V[:,0])<1e-6;c=np.bincount(E.ravel(),minlength=len(V))[:,None]
    K=np.where((sel[F]>0).any(1))[0];T=np.vstack([F[K][:,[0,1,2]],F[K][:,[0,2,3]],F[K][:,[1,2,3]],F[K][:,[1,3,0]]])
    def bad(V):
        q=V[T];m=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);G=grad(q.mean(1),p);c=(m*G).sum(1)/np.linalg.norm(m,axis=1).clip(1e-9)/np.linalg.norm(G,axis=1).clip(1e-9);return c
    for _ in range(n):
        d=V[E[:,1]]-V[E[:,0]];l=np.linalg.norm(d,axis=1)[:,None].clip(.1);f=d/l*np.where(l<L,l-L,(l-L)*.35);S=np.zeros_like(V);np.add.at(S,E[:,0],f);np.add.at(S,E[:,1],-f)
        N=V+S/c*.4*sel[:,None];N[x0,0]=0;N=np.where((sel>0)[:,None],project(N,p,3),V);N[x0,0]=0
        for _ in range(6):
            w=T[bad(N)<.35]
            if not len(w):break
            w=np.unique(w);N[w]=V[w]
        V=N
    return V
def subdivide(V,F):
    """한 번 잘게 나누기(Catmull-Clark). 점 번호 순서는 모양과 상관없이 늘 같다."""
    n=len(V);C=V[F].mean(1);ed=np.sort(np.vstack([F[:,[i,(i+1)%4]] for i in range(4)]),1);E,inv=np.unique(ed,axis=0,return_inverse=True);inv=inv.ravel()
    fc=np.tile(np.arange(len(F)),4);cnt=np.bincount(inv);S=np.zeros((len(E),3));np.add.at(S,inv,C[fc])
    M=V[E].mean(1);EP=np.where((cnt==2)[:,None],(M+S/cnt[:,None])/2,M)
    val=np.bincount(E.ravel(),minlength=n);Fs=np.zeros((n,3));fcnt=np.zeros(n);np.add.at(Fs,F.ravel(),np.repeat(C,4,0));np.add.at(fcnt,F.ravel(),1)
    Ms=np.zeros((n,3));np.add.at(Ms,E.ravel(),np.repeat(M,2,0))
    VP=(Fs/fcnt[:,None]+2*Ms/val[:,None]+(val-3)[:,None]*V)/val[:,None]
    bd=E[cnt==1]
    if len(bd):
        B=np.zeros((n,3));k=np.zeros(n);np.add.at(B,bd[:,0],V[bd[:,1]]);np.add.at(B,bd[:,1],V[bd[:,0]]);np.add.at(k,bd.ravel(),1);j=k==2;VP[j]=.75*V[j]+B[j]/8
    e=inv.reshape(4,-1).T+n+len(F);f=np.arange(len(F))+n
    return np.vstack([VP,C,EP]),np.vstack([np.stack([F[:,i],e[:,i],f,e[:,i-1]],1) for i in range(4)])
FOOT=dict(cage=0,ce=0,fr=3,fe=8)
def build(style):
    p=PARAM[style];V,F,key=cage(p); bad=np.isnan(V).any(1)
    if bad.any(): print('못 찾은 점',[k for k,i in key.items() if bad[i]])
    n=len(V);sel=np.zeros(n)
    for k,i in key.items():
        if k[0]=='t' and k[1]>=5 and k[1]<=13: sel[i]=1
        if k[0]=='a' and k[1]<=2: sel[i]=1
        if k[0]=='c' or(k[0]=='t' and k[1]<=1) or(k[0]=='l' and k[1]<=1): sel[i]=1
        if k[0] in 'ef': sel[i]=FOOT['cage']
    half=suit(key,F,n); tg=np.zeros((n,3)); tg[:,0]=[k[0]=='a' for k in key]; tg[:,1]=[k[0] in 'lfe' for k in key]; V,F,idx=mirror(V,F,key); TG=np.zeros((len(V),3)); TG[:n]=tg; TG[idx]=tg; half=np.r_[half,half]; s=np.zeros(len(V)); s[:n]=sel; s[idx]=sel
    F=orient(V,F);V=relax(V,F,p,s)
    if FOOT['ce']: V=even(V,F,p,np.clip((95-V[:,2])/20,0,1),FOOT['ce'],40)
    V2,F2=subdivide(V,F); global TAG; TAG=subdivide(TG,F)[0];x0=np.abs(V2[:,0])<1e-6
    V2=project(V2,p,4); V2[x0,0]=0
    # 겨드랑이·가랑이처럼 칸이 몰린 곳을 겉면 위에서 고르게 편다
    q=np.abs(V2[:,0:1])*[1,0,0]+V2*[0,1,1]; near=lambda c,a,b:np.clip((b-np.linalg.norm(q-c,axis=1))/(b-a),0,1)
    V2=even(V2,F2,p,near([102,18,585],35,65),8 if style=='Boy' else 6.4,60)
    ft=np.clip((95-V2[:,2])/20,0,1); V2=relax(V2,F2,p,ft,FOOT['fr']) if FOOT['fr'] else V2; V2=even(V2,F2,p,ft,FOOT['fe'],30)
    V2=relax(V2,F2,p,near([10,14,385],25,45),20)
    return V,F,V2,F2,np.tile(half,4)
def suit(key,F,n):
    """몸에 붙는 민소매·반바지가 덮는 격자 면. 경계가 격자 줄과 같아서 또렷하고 두 몸이 똑같다."""
    c=np.zeros(n,bool)
    for k,i in key.items(): c[i]=k[0]=='c' or(k[0]=='t' and k[1]<=12) or(k[0]=='l' and k[1]<=4)
    return c[F].all(1)
if __name__=='__main__':
    out={}
    for g in('Boy','Girl'):
        V,F,V2,F2,fs=build(g); inn=np.ones(len(V2)); np.minimum.at(inn,F2.ravel(),np.repeat(fs.astype(float),4)); mask=inn; out[g+'/FS']=fs; out[g+'/T']=TAG[:,:2]
        n=grad(V2,PARAM[g]);n/=np.linalg.norm(n,axis=1)[:,None]; V2=V2+n*(mask*2.5)[:,None]; out[g+'/S']=mask
        out.update({g+'/C':V,g+'/CF':F,g+'/P':V2,g+'/F':F2}); print(g,'격자',len(F),'→ 네모',len(F2),'삼각',2*len(F2),'점',len(V2))
    print('점 구성 같음',np.array_equal(out['Boy/F'],out['Girl/F'])); np.savez('body.npz',**out)
