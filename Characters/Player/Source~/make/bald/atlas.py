# 새 얼굴용 표정 9칸 + 민얼굴 바탕 → ../game/{Face,FaceMask,Head,HairMask}_{g}.png. 눈은 높이 0.274 위, 입은 0.267 아래(셰이더가 0.271에서 가른다). 머리카락 표시는 전부 초록
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
N=683;H=700
def matte(a,skin):
    d=np.linalg.norm(a-skin,axis=-1);al=np.clip((d-9)/34,0,1);c=np.where(al[...,None]>.02,(a-(1-al[...,None])*skin)/al[...,None].clip(.02),a).clip(0,255);return al,c
def under(a,ok,s=14):
    w=ok.astype(float);k=nd.gaussian_filter(w,s);return np.stack([nd.gaussian_filter(a[...,i]*w,s) for i in range(3)],-1)/k[...,None].clip(1e-6)
def over(d,s):  # s를 d 위에
    al=s[0]+d[0]*(1-s[0]);c=(s[1]*s[0][...,None]+d[1]*(d[0]*(1-s[0]))[...,None])/al[...,None].clip(1e-6);return al,c
for g in('Boy','Girl'):
    n=np.load(f'n9_{g}.npz');im,X,Z=n['im'].astype(float),n['X'],n['Z'];XX,ZZ=np.meshgrid(X,Z);tt=np.asarray(Image.open(f'tt_{g}.png').convert('RGB')).astype(float);hair=np.load(f'c_{g}.npz')['hair']
    px=lambda x:(np.asarray(x)+225)/450*699;pz=lambda z:(1240-np.asarray(z))/500*777;disk=lambda r:np.hypot(*np.ogrid[-r:r+1,-r:r+1])<=r
    lum=lambda a:a@[.3,.59,.11]
    def skinlike(a):r,gr,b=a[...,0],a[...,1],a[...,2];return (r>225)&(gr>165)&(gr<222)&(b>140)&(r-b>28)
    def feats(a,box,bad=None):
        ok=skinlike(a);ok&=~nd.binary_dilation(~ok,disk(4))
        if bad is not None:ok&=~bad
        al,c=matte(a,under(a,ok));core=nd.binary_erosion(nd.binary_fill_holes(nd.binary_closing(al>.6,disk(2))),disk(2));al=np.where(core,1,al);c=np.where(core[...,None],a,c);al=al*box
        return al,c
    #  눈썹: tt(보통)와, 가려지지 않은 쪽을 떠서 뒤집은 것
    mir=lambda t,ax:tuple(np.stack([nd.shift(v[:,::-1],(0,2*px(ax)-699),order=1) for v in np.moveaxis(np.atleast_3d(m),-1,0)],-1).squeeze() for m in t)
    eye=nd.gaussian_filter
    ax=2.25 if g=='Boy' else 0.
    def stroke(P):
        P=np.array(P,float);t=np.linspace(0,len(P)-1,160);from scipy.interpolate import CubicSpline as C;q=C(range(len(P)),P)(t);i=Image.new('L',(700*4,778*4));w=ImageDraw.Draw(i)
        for x,z,r in q:x,y,r=px(x)*4,pz(z)*4,r*1.555*4;w.ellipse((x-r,y-r,x+r,y+r),fill=255)
        return np.asarray(i.resize((700,778),Image.LANCZOS))/255.
    al0,c0=feats(tt,np.ones(tt.shape[:2]))
    browcol=np.array([29,35,108.]) if g=='Boy' else None
    top=ZZ>(1003 if g=='Girl' else 0)
    if g=='Boy':
        bc=(tt[...,2]>tt[...,0]+30)&(np.linalg.norm(tt-browcol,axis=-1)<34)&(ZZ>930);l,k=nd.label(bc);sz=nd.sum(bc,l,range(1,k+1));bm=nd.binary_fill_holes(nd.binary_opening(nd.binary_closing(np.isin(l,[i+1 for i in np.argsort(sz)[::-1][:2]]),disk(4)),disk(4)))
    else:bm=(ZZ>1003)
    ns=nd.gaussian_filter(bm.astype(float),.9);ni=nd.distance_transform_edt(~nd.binary_erosion(bm,disk(2)),return_indices=True)[1];normal=(ns,c0[tuple(ni)]);bm=nd.binary_dilation(bm,disk(3));side=(XX<0) if g=='Boy' else (XX>0)
    def lift(c,zlo,poly=None):
        a=im[c];box=side&(ZZ>zlo)&(abs(XX)<(164 if g=='Boy' else 150))
        if g=='Boy':m=(a[...,2]>a[...,0]+25)&(np.linalg.norm(a-browcol,axis=-1)<34)&box
        else:m=(a[...,0]-a[...,2]>45)&(a[...,0]<232)&(lum(a)>45)&(lum(a)<185)&box&~nd.binary_dilation(hair,disk(3))
        l,k=nd.label(nd.binary_opening(m,disk(1)));sz=nd.sum(m,l,range(1,k+1)) if k else [0]
        cand=[i for i in np.argsort(sz)[::-1] if sz[i]>200];pick=None
        for i in cand:
            zs=ZZ[l==i+1];xs=abs(XX[l==i+1])
            if zs.max()<1072 and np.ptp(xs)>50:pick=i+1;break
        assert pick,(g,c,[(sz[i],ZZ[l==i+1].min(),ZZ[l==i+1].max()) for i in cand[:4]])
        f=nd.binary_fill_holes(nd.binary_closing(l==pick,disk(4)));f=nd.binary_opening(f,disk(2));soft=eye(f.astype(float),.9);idx=nd.distance_transform_edt(~nd.binary_erosion(f,disk(2)),return_indices=True)[1];cc=np.stack([eye(a[...,i][tuple(idx)],1.2) for i in range(3)],-1)
        one=(soft,cc);print(g,c,'눈썹 x',np.abs(XX[f]).min().round(),np.abs(XX[f]).max().round(),'z',ZZ[f].min().round(),ZZ[f].max().round());return over(one,mir(one,ax))
    def drawn(P):
        s=stroke(P);one=(s,np.broadcast_to(browcol,(*s.shape,3)).copy());return over(one,mir(one,ax))
    if g=='Boy':
        up=drawn([(-142,985,3.5),(-124,1000,8.5),(-100,1014,11.5),(-76,1021,12),(-55,1015,10.5),(-42,1004,7.5),(-35,996,4)]);ch=drawn([(-142,981,3),(-123,996,8.5),(-100,1008,11.5),(-78,1013.5,12.5),(-56,1007,10.5),(-42,997,6.5),(-33,987,2.8)])
        B=[normal,up,ch,lift(3,930),lift(4,925),lift(5,960),normal,ch,normal]
    else:B=[lift(0,1003),lift(1,1005),lift(2,1005),lift(3,960),lift(4,960),lift(5,1003),lift(0,1003),lift(7,1003),lift(8,1003)]
    #  눈·입·볼: 옛 얼굴에 얹은 모습에서 살을 뺀 것. 머리카락이 가린 곳은 tt(보통)나 반대쪽에서 가져온다
    cells=[];masks=[]
    for c in range(9):
        a=im[c];zt=np.where(True,1002,0);bad=nd.binary_dilation(hair,disk(3))
        if g=='Boy':
            bl=(a[...,2]>a[...,0]+25)&(np.linalg.norm(a-browcol,axis=-1)<60)&(ZZ>935)&(abs(XX)>18);bad=bad|nd.binary_dilation(bl&((c!=5)|(ZZ>964)),disk(4))|nd.binary_dilation(B[c][0]>.05,disk(3))
        else:
            b=nd.binary_dilation(B[c][0]>.05,disk(10 if c==4 else 5));bad=bad|b
        box=(abs(XX)<176)&(ZZ<1003)&(ZZ>768)&~bad;al,cc=feats(a,box,bad);al=nd.gaussian_filter(al*nd.binary_opening(al>.12,disk(1)),.4)
        if c in(0,1,2,3,4,5,8):   # 뜬 눈의 가린 끝은 보통 눈에서
            fill=bad&(ZZ<1000)&(ZZ>880)&(abs(XX)>95)&(al0>0)&~bm&~(B[c][0]>.02);al=np.where(fill,al0,al);cc=np.where(fill[...,None],c0,cc)
        elif g=='Girl':
            m=mir((al,cc),ax);fill=bad&(XX<-95)&(ZZ<1000);al=np.where(fill,m[0],al);cc=np.where(fill[...,None],m[1],cc)
        l,k=nd.label(al>.1);i=range(1,k+1);sz=nd.sum(al>.1,l,i);mx=nd.maximum(al,l,i);cx=nd.mean(abs(XX),l,i);cz=nd.mean(ZZ,l,i);wd=nd.maximum(abs(XX),l,i)
        good=[j+1 for j in range(k) if (mx[j]>.8 and sz[j]>260 and cx[j]<150 and not (cz[j]>975 and sz[j]<1500) and not (cx[j]<20 and cz[j]>950)) or (95<cx[j]<152 and 838<cz[j]<880 and wd[j]<160 and mx[j]>.12 and sz[j]>12) or (cx[j]<60 and cz[j]<865 and mx[j]>.4)]
        gk=nd.binary_dilation(np.isin(l,good),disk(2));al=np.where(gk&~((ZZ<836)&(abs(XX)>95)),al,0)
        r=over((al,cc),B[c]);cells.append(r);masks.append(B[c][0])
    #  마무리: 또렷한 그림에서 떨어진 흐린 찌꺼기를 지우고, 볼 표시는 아홉 칸에 똑같이 찍는다(깜박일 때 칸이 바뀌어도 그대로 보인다)
    def marks(al,c):   # 볼 자리 안에 통째로 들어 있는 작은 조각들
        l,k=nd.label(al>.06);i=range(1,k+1);f=lambda q,v:q(v,l,i);ok=(f(nd.minimum,abs(XX))>84)&(f(nd.maximum,abs(XX))<172)&(f(nd.minimum,ZZ)>832)&(f(nd.maximum,ZZ)<886)&(f(nd.sum,np.ones_like(al))<700);return l,[j+1 for j in np.nonzero(ok)[0]]
    def blush(src,side):
        al,cc=cells[src];l,b=marks(al,src);b=[q for q in b if side[l==q].all()];w=nd.sum(al,l,b);keep=np.isin(l,[b[q] for q in np.argsort(w)[::-1][:3]]);return np.where(keep,al,0),cc
    if g=='Boy':B3=blush(0,XX>0)
    else:   # 왼쪽 셋이 가장 깨끗하다. 오른쪽은 그것을 옮겨 찍는다(기우는 방향이 같다)
        L=blush(0,XX<0);cx=XX[L[0]>.3];d=int(round(-(cx.min()+cx.max())/450*699));R=(np.roll(L[0],d,1),np.roll(L[1],d,1));B3=over(L,R)
    for c in range(9):
        al,cc=cells[c];a=im[c]
        if c==5 and g=='Girl':   # 소용돌이 눈알은 살과 색이 비슷해 빼기로 못 뜬다. 반듯한 타원이라 그 안을 통째로 쓴다
            yy,xx=np.ogrid[:a.shape[0],:a.shape[1]];e=np.maximum(*[np.clip((1-np.hypot((xx-x)/75.,(yy-492.5)/81.))*75+.5,0,1) for x in(205,495.5)]);al=np.maximum(al*(e==0),e);cc=np.where(e[...,None]>0,a,cc)
        if c==5 and g=='Boy':al=np.where((cc[...,0]-cc[...,2]>18)&(lum(cc)>70)&(ZZ>880)&(B[c][0]<.05),0,al)
        l,b=marks(al,c);al=np.where(np.isin(l,b),0,al);al=np.where(nd.binary_dilation(al>.55,disk(2)),al,0);cells[c]=over((al,cc),B3)
    #  민얼굴: 보통 얼굴에서 눈·눈썹·입·볼을 지운다
    w=nd.binary_dilation((al0>.06)|(cells[0][0]>.05),disk(5));w&=~((abs(XX)<30)&(ZZ>862)&(ZZ<905));base=tt.copy();sm=under(tt,~w,9);sm2=under(tt,~w,30);k=nd.gaussian_filter((~w).astype(float),9);k=np.clip(k*8,0,1)[...,None];fl=sm*k+sm2*(1-k);wf=nd.gaussian_filter(w.astype(float),2.5)[...,None];base=tt*(1-wf)+fl*wf
    w=nd.binary_dilation((al0>.05)|(cells[0][0]>.05),disk(9));w|=w[:,::-1];r_=np.hypot(XX/192,(ZZ-965)/222);sy=(tt+tt[:,::-1])/2;K=[(~w&(abs(r_-c)<.05)) for c in np.arange(0,1.3,.05)];col=np.array([np.median(sy[k],0) if k.sum()>200 else [np.nan]*3 for k in K]);cs=np.arange(0,1.3,.05)
    base=np.stack([np.interp(r_,cs[~np.isnan(col[:,i])],nd.gaussian_filter1d(col[~np.isnan(col[:,i]),i],1.2)) for i in range(3)],-1);nose=nd.gaussian_filter(np.clip((30-abs(XX))/10,0,1)*np.clip((ZZ-866)/8,0,1)*np.clip((906-ZZ)/8,0,1),2)[...,None];base=base+(tt-nd.gaussian_filter(tt,(12,12,0)))*nose
    Image.fromarray(np.uint8(base.clip(0,255))).resize((512,512),3).save(f'../game/Head_{g}.png');np.savez(f'at_{g}.npz',base=base)
    at=np.zeros((2048,2048,4));gm=np.zeros((2048,2048))
    yy,xx=np.mgrid[0:2048,0:2048];U,V=(xx+.5)/2048*3,(yy+.5)/2048*3;ci,ri=U.astype(int),V.astype(int);u,v=U-ci,1-(V-ri);sx,sz=px((u-.5)*480),pz((v+1.53125)*480)
    for c in range(9):
        m=(ri*3+ci)==c;al,cc=cells[c];idx=nd.distance_transform_edt(al<.15,return_indices=True)[1];cc=cc[tuple(idx)];q=[sz[m],sx[m]]
        at[m,3]=nd.map_coordinates(al,q,order=3).clip(0,1)*255;at[m,:3]=np.stack([nd.map_coordinates(cc[...,i],q,order=1,mode='nearest') for i in range(3)],-1);gm[m]=nd.map_coordinates(masks[c],q,order=1).clip(0,1)
    Image.new('RGB',(32,32),(0,255,0)).save(f'../game/HairMask_{g}.png');Image.fromarray(np.uint8(at.clip(0,255).round())).save(f'../game/Face_{g}.png');Image.fromarray(np.uint8(np.stack([gm*0,gm*255,gm*0],-1))).save(f'../game/FaceMask_{g}.png')
    s=[Image.fromarray(np.uint8((base*(1-cells[c][0][...,None])+cells[c][1]*cells[c][0][...,None]).clip(0,255))).crop((40,170,660,760)) for c in range(9)];o=Image.new('RGB',(1860,1770));[o.paste(i,((j%3)*620,(j//3)*590)) for j,i in enumerate(s)];o.save(f'at_{g}.png')
o=Image.new('RGB',(1800,860))
for i,g in enumerate(('Boy','Girl')):o.paste(Image.open(f'at_{g}.png').resize((895,852),3),(i*905,0))
o.save('zz.png')
