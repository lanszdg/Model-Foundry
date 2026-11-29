"""Independent float64 PyTorch composition reference. No browser graph operators are imported."""
from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path('.test-artifacts/v17-python').resolve()))
import torch
import torch.nn.functional as F
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

def reference(e):
 c=e['config'];row=e['row'];d=c['hidden'];flat=torch.tensor(e['parameters'],requires_grad=True)
 P={p['name']:flat[p['offset']:p['offset']+p['length']].reshape(p['shape']) for p in e['spec']}
 def linear(x,p):return F.linear(x,P[p+'.weight'].T,P.get(p+'.bias'))
 def ln(x,p,eps=1e-6):return F.layer_norm(x,[x.shape[-1]],P.get(p+'.weight'),P.get(p+'.bias'),eps)
 def rms(x,w):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*P[w]
 def attend(q,k,v,heads,causal=False,mask=None):
  hd=q.shape[-1]//heads;qh=q.reshape(-1,heads,hd).transpose(0,1);kh=k.reshape(-1,heads,hd).transpose(0,1);vh=v.reshape(-1,heads,v.shape[-1]//heads).transpose(0,1)
  return F.scaled_dot_product_attention(qh,kh,vh,attn_mask=mask,is_causal=causal).transpose(0,1).flatten(1)
 def splitrope(x,heads,coords,theta):
  hd=x.shape[-1]//heads;a=x.reshape(-1,heads,hd);axes=torch.tensor(coords);freq=theta**(-torch.arange(0,hd,2)/hd);phase=torch.stack([axes[:,i%3]*f for i,f in enumerate(freq)],-1)[:,None,:];left,right=a.chunk(2,-1)
  return torch.cat([left*phase.cos()-right*phase.sin(),left*phase.sin()+right*phase.cos()],-1).flatten(1)
 def worldrope(x,heads,coords):
  hd=x.shape[-1]//heads;a=x.reshape(-1,heads,hd);w=2*((hd//3)//2);out=[];coords=torch.tensor(coords)
  for axis in range(3):
   piece=a[...,axis*w:(axis+1)*w];phase=coords[:,axis,None]*10000**(-torch.arange(0,w,2)/w);co=phase.cos()[:,None,:];si=phase.sin()[:,None,:];left,right=piece[...,::2],piece[...,1::2];out.append(torch.stack([left*co-right*si,left*si+right*co],-1).flatten(-2))
  return torch.cat(out+[a[...,3*w:]],-1).flatten(1)
 def vision(frame):
  v=c['vision'];grid=v['grid'];patch=v['patch'];raw=[];coords=[];vh=v['hidden'];heads=v['heads'];hd=vh//heads
  for by in range(grid//2):
   for bx in range(grid//2):
    for yy in range(2):
     for xx in range(2):
      y=by*2+yy;x=bx*2+xx;coords.append([0,y,x])
      for ch in range(3):
       for dt in range(v['tubelet']):
        for dy in range(patch):
         for dx in range(patch):
          ix=min(frame['width']-1,int((x*patch+dx+.5)*frame['width']/(grid*patch)));iy=min(frame['height']-1,int((y*patch+dy+.5)*frame['height']/(grid*patch)));raw.append((frame['pixels'][(iy*frame['width']+ix)*3+ch]-.5)/.5)
  x=linear(torch.tensor(raw).reshape(-1,3*v['tubelet']*patch**2),'visual.patch_embed.proj');coords=torch.tensor(coords);side=int(math.sqrt(v['positions']));table=P['visual.pos_embed.weight'].reshape(side,side,vh).permute(2,0,1)[None];pos=F.interpolate(table,size=[grid,grid],mode='bilinear',align_corners=True)[0].permute(1,2,0);x=x+pos[coords[:,1],coords[:,2]];levels=[]
  def rope(a):
   a=a.reshape(-1,heads,hd);half=hd//2;phase=torch.cat([coords[:,1,None]*v['theta']**(-2*torch.arange(half//2)/half),coords[:,2,None]*v['theta']**(-2*torch.arange(half//2)/half)],-1)[:,None,:];l,r=a.chunk(2,-1);return torch.cat([l*phase.cos()-r*phase.sin(),l*phase.sin()+r*phase.cos()],-1).flatten(1)
  for l in range(v['layers']):
   p=f'visual.blocks.{l}.';q,k,value=linear(ln(x,p+'norm1'),p+'attn.qkv').chunk(3,-1);x=x+linear(attend(rope(q),rope(k),value,heads),p+'attn.proj');x=x+linear(F.gelu(linear(ln(x,p+'norm2'),p+'mlp.fc1'),approximate='tanh'),p+'mlp.fc2');levels.append(x)
  merged=ln(x,'visual.merger.norm').reshape(-1,4*vh);output=linear(F.gelu(linear(merged,'visual.merger.fc1')),'visual.merger.fc2');deep=[]
  for i,l in enumerate(c['deepstack']):
   p=f'visual.deepstack_merger_list.{i}.';deep.append(linear(F.gelu(linear(ln(levels[l].reshape(-1,4*vh),p+'norm'),p+'fc1')),p+'fc2'))
  return output,deep
 images=row.get('images') or [row.get('image') or row['frames'][0]];visuals=[vision(f) for f in images] if c['model']!='cosmos3-nano' else [];local=e['trace']['text']['localIds'];u=P['vlm.embed_tokens.weight'][local];indices=torch.tensor(e['vlInput']['positions']);u=u.index_copy(0,indices,torch.cat([v[0] for v in visuals])) if visuals else u;deep=[torch.cat([v[1][i] for v in visuals]) for i in range(len(c['deepstack']))] if visuals else [];axes=e['vlInput']['axes']
 def vlblock(x,l):
  p=f'vlm.layers.{l}.';a=p+'self_attn.';n=rms(x,p+'input_layernorm.weight');h=c['heads'];kv=c['kvHeads'];hd=c['headDim'];q=rms(linear(n,a+'q_proj').reshape(-1,h,hd),a+'q_norm.weight').flatten(1);k=rms(linear(n,a+'k_proj').reshape(-1,kv,hd),a+'k_norm.weight').flatten(1);value=linear(n,a+'v_proj').reshape(-1,kv,hd).repeat_interleave(h//kv,1).flatten(1);q=splitrope(q,h,axes,c['theta']);k=splitrope(k,kv,axes,c['theta']).reshape(-1,kv,hd).repeat_interleave(h//kv,1).flatten(1);x=x+linear(attend(q,k,value,h,True),a+'o_proj');n=rms(x,p+'post_attention_layernorm.weight');return x+linear(F.silu(linear(n,p+'mlp.gate_proj'))*linear(n,p+'mlp.up_proj'),p+'mlp.down_proj')
 def ff(x,p,name,normname):
  n=rms(x,p+normname+'.weight');return x+linear(F.silu(linear(n,p+name+'.gate_proj'))*linear(n,p+name+'.up_proj'),p+name+'.down_proj')
 if c['model']=='cosmos3-nano':
  noisy=torch.tensor(e['trace']['noisy']).reshape(-1,192);sigma=e['options']['time'];temb=linear(F.silu(linear(sinusoid(sigma,256,True),'mot.time_embedder.linear_1')),'mot.time_embedder.linear_2');v=linear(noisy,'mot.proj_in');v=v+torch.cat([torch.zeros_like(temb),temb]).reshape(v.shape);axesgen=[[u.shape[0]+15000+i,0,0] for i in range(v.shape[0])];h=c['heads'];kv=c['kvHeads'];hd=c['headDim']
  for l in range(c['textLayers']):
   p=f'mot.layers.{l}.';a=p+'self_attn.';un=rms(u,p+'input_layernorm.weight');vn=rms(v,p+'input_layernorm_moe_gen.weight')
   def normproj(x,proj,norm,heads):return rms(linear(x,a+proj).reshape(-1,heads,hd),a+norm+'.weight').flatten(1)
   qu=splitrope(normproj(un,'to_q','norm_q',h),h,axes,c['theta']);ku0=normproj(un,'to_k','norm_k',kv);ku=splitrope(ku0,kv,axes,c['theta']);kug=splitrope(ku0,kv,axes,c['theta']);vu=linear(un,a+'to_v');qg=splitrope(normproj(vn,'add_q_proj','norm_added_q',h),h,axesgen,c['theta']);kg=splitrope(normproj(vn,'add_k_proj','norm_added_k',kv),kv,axesgen,c['theta']);vg=linear(vn,a+'add_v_proj');repeat=lambda x:x.reshape(-1,kv,hd).repeat_interleave(h//kv,1).flatten(1);u=u+linear(attend(qu,repeat(ku),repeat(vu),h,True),a+'to_out');v=v+linear(attend(qg,repeat(torch.cat([kug,kg])),repeat(torch.cat([vu,vg])),h),a+'to_add_out');u=ff(u,p,'mlp','post_attention_layernorm');v=ff(v,p,'mlp_moe_gen','post_attention_layernorm_moe_gen')
   if l<len(deep):u=u.index_add(0,indices,deep[l])
  output=linear(rms(v,'mot.norm_moe_gen.weight'),'mot.proj_out');target=torch.tensor(e['trace']['targetVelocity']).reshape(output.shape);loss=(output[1:]-target[1:]).square().mean()
 else:
  for l in range(c['textLayers']):
   u=vlblock(u,l)
   if l<len(deep):u=u.index_add(0,indices,deep[l])
  groot=c['model']=='groot-n1.7'
  u=rms(u,'vlm.norm.weight')
  world_hidden=u
  if groot:
   u=ln(u,'action.vlln',1e-5)
   for l in range(c['vlSelfLayers']):
    p=f'action.vl_self_attention.{l}.';n=ln(u,p+'norm1',1e-5);u=u+linear(attend(linear(n,p+'attn1.to_q'),linear(n,p+'attn1.to_k'),linear(n,p+'attn1.to_v'),c['vlSelfHeads']),p+'attn1.to_out');u=u+linear(F.gelu(linear(ln(u,p+'norm3',1e-5),p+'ff.net.0.proj'),approximate='tanh'),p+'ff.net.2')
  else:u=u[e['vlInput']['embodied']]
  ah=c['actionHidden'];ad=c['actionDimensions'];time=int(e['options']['time']*1000);noisy=torch.tensor(e['trace']['noisy']).reshape(c['chunk'],ad);state=torch.zeros(1,c['stateDimensions']);ns=e['normalization'].get('state',{});state[0,:len(row['state'])]=torch.tensor(row['state']) if groot else (torch.tensor(row['state'])-torch.tensor(ns['mean'][:len(row['state'])]))/torch.tensor(ns['std'][:len(row['state'])])
  def category(x,p):
   if not groot:return linear(x,'action.'+p)
   p='action.'+p;w=P[p+'.weight'];b=P[p+'.bias'];return F.linear(x,w[:w.shape[0]//32].T,b[:w.shape[1]])
  a=category(noisy,'action_encoder.layer1');te=sinusoid(time,ah).expand(c['chunk'],-1);a=category(F.silu(category(torch.cat([a,te],-1),'action_encoder.layer2')),'action_encoder.layer3')+P['action.position_embedding.weight'][:c['chunk']];s=category(F.relu(category(state,'state_encoder.layer1')),'state_encoder.layer2');x=torch.cat([s,a] if groot else [s,P['action.future_tokens.weight'],a]);temb=linear(F.silu(linear(sinusoid(time,256,True,1),'action.model.timestep_encoder.linear_1')),'action.model.timestep_encoder.linear_2')
  for l in range(c['actionLayers']):
   p=f'action.model.transformer_blocks.{l}.';scale,shift=linear(F.silu(temb),p+'norm1.linear').chunk(2,-1);n=F.layer_norm(x,[ah],eps=1e-5)*(1+scale)+shift;memory=u if l%2==0 else n;mask=None
   if groot and l%2==0:
    visual=torch.zeros(u.shape[0],dtype=torch.bool);visual[indices]=True;mask=(~visual if l%4==0 else visual)[None,:]
   x=x+linear(attend(linear(n,p+'attn1.to_q'),linear(memory,p+'attn1.to_k'),linear(memory,p+'attn1.to_v'),c['actionHeads'],mask=mask),p+'attn1.to_out');n=ln(x,p+'norm3',1e-5) if groot else F.layer_norm(x,[ah],eps=1e-5);x=x+linear(F.gelu(linear(n,p+'ff.net.0.proj'),approximate='tanh'),p+'ff.net.2')
  shift,scale=linear(F.silu(temb),'action.model.proj_out_1').chunk(2,-1);x=F.layer_norm(x,[ah],eps=1e-6)*(1+scale)+shift;x=linear(x,'action.model.proj_out_2');output=category(F.relu(category(x,'action_decoder.layer1')),'action_decoder.layer2')[-c['chunk']:];target=torch.tensor(e['trace']['targetVelocity']).reshape(output.shape);mask=torch.tensor(e['trace']['actionMask']).reshape(output.shape);loss=((output-target).square()*mask).sum()/(mask.sum()+(1e-6 if groot else 0))
  if not groot:loss=loss+world_loss(e,c,P,linear,ln,attend,worldrope,world_hidden)
 loss.backward();gradient=flat.grad;expected=torch.tensor(e['gradient']);err=float((gradient-expected).abs().max());oe=float((output.flatten()-torch.tensor(e['velocity'])).abs().max());le=abs(float(loss)-e['loss']);print(json.dumps({'model':c['model'],'lossError':le,'outputMaxError':oe,'gradientMaxError':err}),flush=True)
 assert le<1e-8 and oe<1e-8 and err<1e-7,(le,oe,err)
 selected=[]
 for p in e['spec']:
  part=gradient[p['offset']:p['offset']+p['length']]
  if part.abs().max()>1e-10:
   i=int(part.abs().argmax());selected.append([p['offset']+i,float(part[i])])
 return {'model':c['model'],'config':c,'row':row,'normalization':e['normalization'],'vocabulary':e['vocabulary'],'options':e['options'],'loss':float(loss),'velocity':output.detach().flatten().tolist(),'gradient':selected,'errors':{'loss':le,'output':oe,'gradient':err}}

def sinusoid(time,width,flip=False,shift=0):
 angle=time*torch.exp(-math.log(10000)*torch.arange(width//2)/(width//2-shift));s,co=angle.sin(),angle.cos();return torch.cat([co,s] if flip else [s,co])[None]

def world_loss(e,c,P,linear,ln,attend,rope,hidden):
 row=e['row'];grid=c['worldGrid'];patch=c['patch'];wh=c['worldHidden'];ph=c['worldPredictorHidden'];patches=grid*grid;steps=c['frames']//2
 def block(x,p,heads,coords,mask=None):
  q,k,v=linear(ln(x,p+'norm1'),p+'attn.qkv').chunk(3,-1);x=x+linear(attend(rope(q,heads,coords),rope(k,heads,coords),v,heads,mask=mask),p+'attn.proj');return x+linear(F.gelu(linear(ln(x,p+'norm2'),p+'mlp.fc1')),p+'mlp.fc2')
 def encode(frames):
  raw=[];coords=[]
  for t in range(len(frames)//2):
   for y in range(grid):
    for x in range(grid):
     coords.append([t,y*16/grid,x*16/grid])
     for ch in range(3):
      for dt in range(2):
       for dy in range(patch):
        for dx in range(patch):
         f=frames[2*t+dt];ix=min(f['width']-1,int((x*patch+dx+.5)*f['width']/(grid*patch)));iy=min(f['height']-1,int((y*patch+dy+.5)*f['height']/(grid*patch)));raw.append((f['pixels'][(iy*f['width']+ix)*3+ch]-[.485,.456,.406][ch])/[.229,.224,.225][ch])
  x=linear(torch.tensor(raw).reshape(-1,6*patch*patch),'world_encoder.patch_embed')
  for l in range(c['worldEncoderLayers']):x=block(x,f'world_encoder.blocks.{l}.',c['worldHeads'],coords)
  return ln(x,'world_encoder.norm').detach()
 views=row.get('worldViews') or [row['frames'],row['frames']];target=torch.cat([encode(v)[patches:] for v in views],-1);context=torch.cat([torch.cat([encode(v[:t*2])[-patches:] for t in range(1,steps)]) for v in views],-1);f=linear(context,'world.predictor_embed');a=linear(hidden[e['vlInput']['action']],'world.action_encoder');parts=[];coords=[];ids=[];frame_ids=[]
 for t in range(steps-1):
  parts.extend([a[t*8:(t+1)*8],f[t*patches:(t+1)*patches]])
  for j in range(8):coords.append([t,0,0]);ids.append(t)
  for y in range(grid):
   for x in range(grid):frame_ids.append(len(coords));coords.append([t,y,x]);ids.append(t)
 x=torch.cat(parts);ids=torch.tensor(ids);mask=ids[None,:]<=ids[:,None]
 for l in range(c['worldLayers']):x=block(x,f'world.predictor_blocks.{l}.',c['worldPredictorHeads'],coords,mask)
 x=linear(ln(x[frame_ids],'world.predictor_norm'),'world.predictor_proj');return F.l1_loss(x,target)*.1

if __name__=='__main__':
 cases=[reference(json.loads(Path(f'.test-artifacts/v18-{id}-reference.json').read_text('utf8'))) for id in ['cosmos3-nano','groot-n1.7','vla-jepa']]
 Path('docs/native-composite-golden-v18.json').write_text(json.dumps({'reference':'PyTorch 2.15.0+cpu / float64','cases':cases},ensure_ascii=False,indent=2),encoding='utf8')
