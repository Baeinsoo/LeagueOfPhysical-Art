# 지금 게임 선수를 같은 자세로 (비교용)
import sys,numpy as np
sys.path.insert(0,'.');sys.dont_write_bytecode=True
import player_weights as P
N=sys.argv[1].split(',');HW=P.load(P.WEIGHTS);hw=dict(np.load(P.SOURCE+'/player_head_weights.npz'));out={'names':np.array(N)};print([k for k in HW][:30],list(hw)[:6])
for g in('Boy','Girl'):
    for n in('head','armL','armR','legL','legR','neck','top','shorts','socks','shoes'):
        k=f'{n}_{g}';X=P.MESH[k+'/P'];W=HW[k];out[f'{g}/{n}/F']=P.MESH[k+'/F'];out[f'{g}/{n}/UV']=P.MESH[k+'/UVMap']
        for a in N:out[f'{g}/{n}/{a}']=(X if a=='rest' else P.pose_points(X,W,P.POSES[a]))*3000
np.savez('allo.npz',**out)
