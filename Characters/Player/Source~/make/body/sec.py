
import sys,numpy as np
from PIL import Image,ImageDraw
M=np.load('../../../Archive~/2026-12-original/Source~/player_mesh.npz');z=np.load('fit_Boy.npz');o=Image.new('RGB',(1500,520),'white');d=ImageDraw.Draw(o)
def cut(V,F,ax,c):
    s=V[:,ax]-c;f=F[(s[F].min(1)<0)&(s[F].max(1)>=0)];out=[]
    for t in f:
        p=[]
        for i in range(3):
            a,b=t[i],t[(i+1)%3]
            if (s[a]<0)!=(s[b]<0):k=s[a]/(s[a]-s[b]);p.append(V[a]+k*(V[b]-V[a]))
        if len(p)==2:out.append(p)
    return out
S=[(M['armL_Boy/P']*3000,M['armL_Boy/F'],'gray'),(M['top_Boy/P']*3000,M['top_Boy/F'],'blue'),(z['P'],z['F'],'red')]
for i,(ax,c) in enumerate(((1,20),(1,-10),(1,50))):
    for V,F,col in S:
        for p,q in cut(V,F,ax,c):
            if min(p[0],q[0])<20 or max(p[0],q[0])>220:continue
            f=lambda v:(i*500+(v[0]-20)*2.4,(770-v[2])*2.4);d.line([f(p),f(q)],fill=col,width=2)
o.save('sec.png')
