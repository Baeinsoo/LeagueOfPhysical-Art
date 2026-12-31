# 옷·헤어·머리를 줄인다: blender -b -P dec.py -- <Boy|Girl>  → dec_{g}.npz (P,F,UV; mm)
import bpy,sys,numpy as np
g=sys.argv[-1];M=np.load('../../../Archive~/2026-12-original/Source~/player_mesh.npz')
GOAL=dict(top=3600,shorts=3000,socks=800,shoes=3200,goggles=1700,hair=7000,head=2600)
R={}
for n in ('top','shorts','socks','shoes','goggles'):
    k=f'{n}_{g}'
    if k+'/P' in M:R[n]=(M[k+'/P']*3000,M[k+'/F'],M[k+'/UVMap'])
e=np.load(f'../body/e2_{g}.npz');q,i=np.unique(e['V'].round(3),axis=0,return_inverse=True);f=i.ravel()[e['T']];ok=(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2]);R['hair']=(q,f[ok],e['uv'][ok])
p=np.load(f'../bald/p_{g}.npz');b=np.load('../bald/p_Boy.npz');S,Fh=p['S'],p['F'];R['head']=(S,Fh,np.zeros((len(Fh),3,2)))
out={}
for n,(P,F,U) in R.items():
    me=bpy.data.meshes.new(n);me.from_pydata((P/100).tolist(),[],F.tolist());me.uv_layers.new(name='u').data.foreach_set('uv',np.asarray(U,float).ravel());o=bpy.data.objects.new(n,me);bpy.context.scene.collection.objects.link(o)
    m=o.modifiers.new('d','DECIMATE');m.ratio=min(1,GOAL[n]/len(F));m.use_collapse_triangulate=True
    if n=='head':m.use_symmetry=True;m.symmetry_axis='X'
    r=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh();r.calc_loop_triangles();v=np.array([x.co[:] for x in r.vertices])*100;t=np.array([x.vertices[:] for x in r.loop_triangles]);l=np.array([x.loops[:] for x in r.loop_triangles]);u=np.array([x.uv[:] for x in r.uv_layers[0].data])[l]
    out[n+'/P'],out[n+'/F'],out[n+'/UV']=v,t,u;out[n+'/oP'],out[n+'/oF']=P,F;print('RES',g,n,len(F),'->',len(t))
np.savez(f'dec_{g}.npz',**out)
