"""Run the pinned Cosmos optimizer selection method and official export name map on CPU fixtures."""
from pathlib import Path
import ast,hashlib,itertools,json,math,os,re,sys,types,typing,urllib.request
root=Path.cwd();sys.path.insert(0,str(root/'.test-artifacts/v17-python'))
import torch
revision='a3fb34690e157972a9d04244c11b16022c9d6479'
paths={'optimizer':'cosmos_framework/utils/generator/optimizer.py','exporter':'cosmos_framework/scripts/_convert_model_to_diffusers.py','recipe':'cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py'}
cache=root/'.test-artifacts/cosmos-vision-reference-v36';cache.mkdir(parents=True,exist_ok=True)
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy})) if proxy else urllib.request.build_opener()
sources={};trees={}
for k,p in paths.items():
 target=cache/(k+'.py');url=f'https://raw.githubusercontent.com/NVIDIA/cosmos-framework/{revision}/{p}'
 if not target.exists():target.write_bytes(opener.open(url,timeout=40).read())
 raw=target.read_bytes();sources[k]={'url':url,'sha256':hashlib.sha256(raw).hexdigest()};trees[k]=ast.parse(raw.decode())
remap=ast.literal_eval(next(n.value for n in trees['exporter'].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_ATTN_KEY_REMAP' for t in n.targets)))
keys=ast.literal_eval(next(n.value for n in ast.walk(trees['recipe']) if isinstance(n,ast.keyword) and n.arg=='keys_to_select'))
selected=[n for n in trees['optimizer'].body if isinstance(n,ast.ClassDef) and n.name=='ParamMetadata' or isinstance(n,ast.FunctionDef) and n.name=='_build_params_with_metadata']
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*selected],type_ignores=[])
scope={'NamedTuple':typing.NamedTuple,'math':math,'re':re,'log':types.SimpleNamespace(info=lambda *a,**kw:None)}
exec(compile(ast.fix_missing_locations(module),sources['optimizer']['url'],'exec'),scope)
names=json.loads((root/'.test-artifacts/cosmos-names-v36.json').read_text('utf8'))
def framework(n):
 if n.startswith('mot.'):n=n[4:]
 if n.startswith('vlm.'):return 'language_model.model.'+n[4:]
 if n.startswith('proj_in.'):return 'vae2llm.'+n[len('proj_in.'):]
 if n.startswith('proj_out.'):return 'llm2vae.'+n[len('proj_out.'):]
 if n.startswith('time_embedder.'):return n
 for old,new in remap:
  if new in n:n=n.replace(new,old);break
 return 'language_model.model.'+n if n.startswith(('layers.','norm.','norm_moe_gen.','embed_tokens.','lm_head.')) else 'asset.'+n
class NamedFixture(torch.nn.Module):
 def __init__(self,original):super().__init__();self.values=[(framework(n),torch.nn.Parameter(torch.ones(2,2))) for n in original]
 def named_parameters(self,*args,**kwargs):return iter(self.values)
cases=[]
for width in range(1,len(keys)+1):
 for subset in itertools.combinations(keys,width):
  groups={}
  for kind,original in names.items():
   model=types.SimpleNamespace(net=NamedFixture(original));params=scope['_build_params_with_metadata'](model,list(subset),{},.0001,0,False);picked={id(p) for p,_ in params};groups[kind]={'selected':[n for n,(_,p) in zip(original,model.net.values) if id(p) in picked],'frozen':[n for n,(_,p) in zip(original,model.net.values) if not p.requires_grad]}
  cases.append({'keys':list(subset),'groups':groups})
result={'version':'cosmos-vision-sft-v1','revision':revision,'torch':torch.__version__,'sources':sources,'officialDefaultKeys':keys,'cases':cases,'scope':'unmodified upstream optimizer selection function on named CPU parameter fixtures; inverse official exporter renames; not full model output or checkpoint loading reference'}
(root/'docs/cosmos-upstream-selection-v36.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print('PASS pinned upstream optimizer method, official exporter map,',len(cases),'subsets')
