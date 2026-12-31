# 게임 원본 자료(out/)로 다섯 동작을 그린다: -- <Boy|Girl> <출력> <자세들> <각도들> [cx,cz,폭 | bald]
import bpy,sys,os,json,numpy as np
from mathutils import Vector as Vc
a=sys.argv[sys.argv.index('--')+1:];g,out,N,AN=a[0],a[1],a[2].split(','),[float(x) for x in a[3].split(',')];X4=a[4] if len(a)>4 else '';cell=int(a[5]) if len(a)>5 else 0
S='../../../';OLD=os.environ.get('OLD');me0=np.load('../../../Archive~/2026-12-original/Source~/player_mesh.npz' if OLD else 'out/player_mesh.npz');w0=np.load('../../../Archive~/2026-12-original/Source~/player_weights.npz' if OLD else 'out/player_weights.npz');sk=json.load(open(S+'Source~/player_skeleton.json'));BN=[b['name'] for b in sk['bones']];BI={n:i for i,n in enumerate(BN)};J=np.array([(np.array(sk['world'])@np.array(b['matrix']))[:3,3] for b in sk['bones']])
po=np.load(S+'Source~/player_poses.npz');PO=dict(zip(po['names'].tolist(),po['T']));PO['rest']=np.repeat(np.eye(4)[None],len(BN)-2,0)
def ht(R):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1))
    if a<1e-6:return np.eye(3)
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/(2*np.sin(a));K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+np.sin(a/2)*K+(1-np.cos(a/2))*K@K
def full(t):
    r=[]
    for s in('Right','Left_'):
        sh,ar,j=t[BI[s+'Shoulder']],t[BI[s+'Arm']],J[BI[s+'Arm']];m=np.eye(4);m[:3,:3]=sh[:3,:3]@ht(sh[:3,:3].T@ar[:3,:3]);m[:3,3]=(ar@np.r_[j,1])[:3]-m[:3,:3]@j;r.append(m)
    return np.concatenate([t,r])
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
def mat(im,face=False):
    m=bpy.data.materials.new('m');m.use_nodes=True;nt=m.node_tree;b=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Roughness'].default_value=.75;b.inputs['Specular IOR Level'].default_value=.2;t=nt.nodes.new('ShaderNodeTexImage');t.image=bpy.data.images.load(im);c=t.outputs['Color']
    if face:
        u=nt.nodes.new('ShaderNodeUVMap');u.uv_map='Face';s=nt.nodes.new('ShaderNodeMapping');s.inputs['Scale'].default_value=(1/3,1/3,1);s.inputs['Location'].default_value=(cell%3/3,(2-cell//3)/3,0);f=nt.nodes.new('ShaderNodeTexImage');f.image=bpy.data.images.load(face);nt.links.new(u.outputs[0],s.inputs[0]);nt.links.new(s.outputs[0],f.inputs[0])
        x=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(u.outputs[0],x.inputs[0]);k=nt.nodes.new('ShaderNodeMath');k.operation='COMPARE';k.inputs[1].default_value=.5;k.inputs[2].default_value=.499;nt.links.new(x.outputs[0],k.inputs[0]);mu=nt.nodes.new('ShaderNodeMath');mu.operation='MULTIPLY';nt.links.new(k.outputs[0],mu.inputs[0]);nt.links.new(f.outputs['Alpha'],mu.inputs[1])
        mx=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(mu.outputs[0],mx.inputs[0]);nt.links.new(c,mx.inputs[1]);nt.links.new(f.outputs['Color'],mx.inputs[2]);c=mx.outputs[0]
    nt.links.new(c,b.inputs['Base Color']);return m
T=S+'Textures/Player_%s_'+g+'.png';HR=S+'Textures/Player_Hair_'+g+'.png';HR=HR if os.path.exists(HR) else T%'Head';A=os.path.abspath
M=dict(body=mat(T%'Skin'),head=mat(A(f'Head_{g}.png'),A(f'Face_{g}.png')),hair=mat(HR),top=mat(T%'Top'),shorts=mat(T%'Bottom'),socks=mat(T%'Shoes'),shoes=mat(T%'Shoes'))
if OLD:
    hk=M.pop('body');M.pop('hair');M['head']=mat(S+'Archive~/2026-12-original/Textures/Player_Head_'+g+'.png',S+'Archive~/2026-12-original/Textures/Player_Face_'+g+'.png');M.update({q:hk for q in('armL','armR','legL','legR','neck')})
if g=='Boy' and 'gog' in X4:M['goggles']=mat(T%'Goggles')
if 'bald' in X4:M.pop('hair')
ST=.95;CL=os.environ.get('TOP',g)
if CL!=g:M['top']=mat(S+f'Textures/Player_Top_{CL}.png')
for j,an in enumerate(AN):
    for i,p in enumerate(N):
        t=full(PO[p])
        for n,mt in M.items():
            k=f'{n}_{CL if n=="top" else g}';P,F,U,NN=(me0[k+'/'+q] for q in('P','F','UVMap','N'));ok=~me0[k+'/covered'] if k+'/covered' in me0 and CL==g else np.ones(len(F),bool);F,U,NN=F[ok],U[ok],NN[ok];W=np.zeros((len(P),len(BN)));W[:,[BI[q] for q in w0[k+'/names']]]=w0[k+'/W']
            q=np.einsum('vb,bij,vj->vi',W,t,np.c_[P,np.ones(len(P))],optimize=True)[:,:3]*3;R=np.einsum('vb,bij->vij',W,t[:,:3,:3]);NN=np.einsum('fcij,fcj->fci',R[F],NN);NN/=np.linalg.norm(NN,axis=-1,keepdims=True)
            me=bpy.data.meshes.new('m');me.from_pydata(q.tolist(),[],F.tolist());me.polygons.foreach_set('use_smooth',[True]*len(F));me.uv_layers.new(name='u').data.foreach_set('uv',U.ravel())
            if k+'/Face' in me0:me.uv_layers.new(name='Face').data.foreach_set('uv',me0[k+'/Face'][ok].ravel())
            me.normals_split_custom_set(NN.reshape(-1,3).tolist());me.materials.append(mt);ob=bpy.data.objects.new('o',me);sc.collection.objects.link(ob);ob.rotation_euler.z=np.radians(an);ob.location=(i*ST,0,-j*1.75)
sc.render.engine='CYCLES';sc.cycles.samples=24;sc.cycles.use_denoising=True;sc.view_settings.view_transform='Standard'
pr=bpy.context.preferences.addons['cycles'].preferences;pr.compute_device_type='OPTIX';pr.get_devices()
for x in pr.devices:x.use=x.type=='OPTIX'
sc.cycles.device='GPU'
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;bg=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND');bg.inputs[0].default_value=(.82,.82,.82,1)
l=bpy.data.lights.new('s','SUN');l.energy=1;l.angle=1.2;lo=bpy.data.objects.new('s',l);sc.collection.objects.link(lo);lo.rotation_euler=(.75,0,-.5)
wd=ST*len(N);ht_=1.75*len(AN);cd=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cd);sc.collection.objects.link(co);sc.camera=co;cd.type='ORTHO';cd.ortho_scale=max(wd,ht_);co.location=(wd/2-ST/2,-20,.72-(len(AN)-1)*.875);co.rotation_euler=(np.pi/2,0,0)
k=2100/max(wd,ht_);sc.render.resolution_x=int(wd*k);sc.render.resolution_y=int(ht_*k)
if X4 and X4[0] in '-0123456789':cx,cz,ww=[float(v) for v in X4.split(',')[:3]];cd.ortho_scale=ww;co.location=(cx,-20,cz);sc.render.resolution_x=700;sc.render.resolution_y=700
sc.render.filepath=out;bpy.ops.render.render(write_still=True)
