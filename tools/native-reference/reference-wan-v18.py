"""Frozen Wan 2.2 codec: independent NCTHW PyTorch reference for chunked encode/decode."""
from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path('.test-artifacts/v17-python').resolve()))
import torch
import torch.nn.functional as F
torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
e=json.loads(Path('.test-artifacts/wan-v18-reference.json').read_text('utf8'));c=e['config'];P={p['name'][4:]:torch.tensor(p['values'],dtype=torch.float64).reshape(p['shape']) for p in e['spec']}
def conv(x,p,cache=None,k=(3,3,3),stride=(1,1,1),pad=(2,1,1),extra=False):
 w=P[p+'.weight'].reshape(*k,x.shape[1],-1).permute(4,3,0,1,2);b=P[p+'.bias'];history=None if cache is None else cache.get(p);past=pad[0]
 if history is not None and past:xp=torch.cat([history,x],2);missing=max(0,past-history.shape[2]);xp=F.pad(xp,(pad[2],pad[2],pad[1],pad[1],missing,0))
 else:xp=F.pad(x,(pad[2],pad[2],pad[1],pad[1],past,0))
 if cache is not None and k[0]>1 and not extra:cache[p]=torch.cat([history,x],2)[:,:,-2:] if history is not None else x[:,:,-2:]
 return F.conv3d(xp,w,b,stride=stride)
def norm(x,p):return x*torch.rsqrt(x.square().mean(1,keepdim=True)+1e-12)*P[p+'.gamma'][None,:,None,None,None]
def res(x,p,cache):
 y=conv(F.silu(norm(x,p+'.norm1')),p+'.conv1',cache);y=conv(F.silu(norm(y,p+'.norm2')),p+'.conv2',cache);return y+(conv(x,p+'.conv_shortcut',k=(1,1,1),pad=(0,0,0)) if p+'.conv_shortcut.weight' in P else x)
def mid(x,p,cache):
 x=res(x,p+'.resnets.0',cache);n=norm(x,p+'.attentions.0.norm');qkv=conv(n,p+'.attentions.0.to_qkv',k=(1,1,1),pad=(0,0,0));b,ch,t,h,w=qkv.shape;q,k,v=qkv.reshape(b,3,ch//3,t,h*w).permute(1,0,3,4,2).unbind(0);out=F.scaled_dot_product_attention(q,k,v).permute(0,3,1,2).reshape(b,ch//3,t,h,w);x=x+conv(out,p+'.attentions.0.proj',k=(1,1,1),pad=(0,0,0));return res(x,p+'.resnets.1',cache)
def shortcut_down(x,co,ft,fs):
 pt=(-x.shape[2])%ft;x=F.pad(x,(0,0,0,0,pt,0));b,ch,t,h,w=x.shape;z=x.reshape(b,ch,t//ft,ft,h//fs,fs,w//fs,fs).permute(0,1,3,5,7,2,4,6).reshape(b,ch*ft*fs*fs,t//ft,h//fs,w//fs);return z.reshape(b,co,-1,t//ft,h//fs,w//fs).mean(2)
def shortcut_up(x,co,ft,fs,first):
 z=x.repeat_interleave(co*ft*fs*fs//x.shape[1],1);b,_,t,h,w=z.shape;z=z.reshape(b,co,ft,fs,fs,t,h,w).permute(0,1,5,2,6,3,7,4).reshape(b,co,t*ft,h*fs,w*fs);return z[:,:,ft-1:] if first else z
def encode_chunk(x,cache,first):
 b,ch,t,h,w=x.shape;x=x.reshape(b,ch,t,h//2,2,w//2,2).permute(0,1,4,6,2,3,5).reshape(b,ch*4,t,h//2,w//2);x=conv(x,'encoder.conv_in',cache)
 for i in range(4):
  p=f'encoder.down_blocks.{i}';old=x
  for j in range(2):x=res(x,p+f'.resnets.{j}',cache)
  if i<3:
   x=conv(F.pad(x,(0,1,0,1,0,0)),p+'.downsampler.resample',k=(1,3,3),stride=(1,2,2),pad=(0,0,0))
   if i>0:
    key=p+'.time';previous=cache.get(key);cache[key]=x[:,:,-1:]
    if not first:x=conv(torch.cat([previous,x],2),p+'.downsampler.time_conv',k=(3,1,1),stride=(2,1,1),pad=(0,0,0),extra=True)
  x=x+shortcut_down(old,x.shape[1],2 if i in (1,2) else 1,2 if i<3 else 1)
 x=mid(x,'encoder.mid_block',cache);x=conv(F.silu(norm(x,'encoder.norm_out')),'encoder.conv_out',cache);return conv(x,'quant_conv',k=(1,1,1),pad=(0,0,0))
def decode_chunk(x,cache,first):
 x=conv(x,'post_quant_conv',k=(1,1,1),pad=(0,0,0));x=conv(x,'decoder.conv_in',cache);x=mid(x,'decoder.mid_block',cache)
 for i in range(4):
  p=f'decoder.up_blocks.{i}';old=x
  for j in range(3):x=res(x,p+f'.resnets.{j}',cache)
  if i<3:
   if i<2 and not first:
    n=conv(x,p+'.upsampler.time_conv',cache,k=(3,1,1),pad=(2,0,0));b,ch,t,h,w=n.shape;x=n.reshape(b,2,ch//2,t,h,w).permute(0,2,3,1,4,5).reshape(b,ch//2,t*2,h,w)
   x=x.repeat_interleave(2,3).repeat_interleave(2,4);x=conv(x,p+'.upsampler.resample',k=(1,3,3),pad=(0,1,1));x=x+shortcut_up(old,x.shape[1],2 if i<2 else 1,2,first)
 x=conv(F.silu(norm(x,'decoder.norm_out')),'decoder.conv_out',cache);b,ch,t,h,w=x.shape;return x.reshape(b,3,2,2,t,h,w).permute(0,1,4,5,2,6,3).reshape(b,3,t,h*2,w*2)
raw=[]
for frame in e['frames']:
 src=torch.tensor(frame['pixels']).reshape(frame['height'],frame['width'],3);ids=(torch.arange(c['image'])+.5)*frame['width']/c['image'];ys=(torch.arange(c['image'])+.5)*frame['height']/c['image'];raw.append(src[ys.long()[:,None],ids.long()[None,:]].permute(2,0,1)*2-1)
x=torch.stack(raw,1)[None];cache={};encoded=torch.cat([encode_chunk(x[:,:,:1],cache,True),encode_chunk(x[:,:,1:5],cache,False)],2)[:,:48];vae_config=json.loads(Path('.test-artifacts/v12-evidence/cosmos3-nano/vae/config.json').read_text('utf8'));mean=torch.tensor(vae_config['latents_mean'])[None,:,None,None,None];std=torch.tensor(vae_config['latents_std'])[None,:,None,None,None];encoded=(encoded-mean)/std;expected=torch.tensor(e['encoded']['values']).reshape(*e['encoded']['shape']).permute(3,0,1,2)[None];enc_error=float((encoded-expected).abs().max());cache={};decoded=torch.cat([decode_chunk(encoded[:,:,i:i+1]*std+mean,cache,i==0) for i in range(encoded.shape[2])],2);decoded=((decoded+1)/2).clamp(0,1).permute(0,2,3,4,1).flatten();target=torch.tensor([v for f in e['decoded'] for v in f['pixels']]);dec_error=float((decoded-target).abs().max());print(json.dumps({'codec':'Wan2.2','encodeMaxError':enc_error,'decodeMaxError':dec_error,'frames':len(e['decoded'])}),flush=True);assert enc_error<1e-8 and dec_error<1e-8
Path('docs/native-wan-golden-v18.json').write_text(json.dumps({'config':c,'frames':e['frames'],'encoded':encoded.permute(0,2,3,4,1).flatten().tolist(),'decoded':decoded.tolist(),'encodeMaxError':enc_error,'decodeMaxError':dec_error},indent=2),encoding='utf8')
