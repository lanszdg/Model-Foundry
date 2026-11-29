"""Execute the pinned upstream GR00T tuning methods on small CPU PyTorch modules."""
from pathlib import Path
import ast,hashlib,itertools,json,logging,os,sys,types,urllib.request
root=Path.cwd();sys.path.insert(0,str(root/'.test-artifacts/v17-python'))
import torch
from torch import nn
revision='708617f5716c63fc0a327391492ea2b91977ae90'
paths={'backbone':'gr00t/model/modules/qwen3_backbone.py','action':'gr00t/model/gr00t_n1d7/gr00t_n1d7.py'}
cache=root/'.test-artifacts/groot-policy-v33';cache.mkdir(parents=True,exist_ok=True)
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy})) if proxy else urllib.request.build_opener()
sources={};methods={}
for kind,path in paths.items():
 url=f'https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/{revision}/{path}'
 target=cache/Path(path).name
 if not target.exists():target.write_bytes(opener.open(url,timeout=40).read())
 raw=target.read_bytes();tree=ast.parse(raw.decode('utf8'));class_name='Qwen3Backbone' if kind=='backbone' else 'Gr00tN1d7ActionHead';node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
 selected=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ['set_trainable_parameters','set_frozen_modules_to_eval_mode']]
 scope={'logger':logging.getLogger('reference')};exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),url,'exec'),scope)
 methods[kind]={n.name:scope[n.name] for n in selected};sources[kind]={'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'methods':list(methods[kind])}
class Language(nn.Module):
 def __init__(self):
  super().__init__();self.embed_tokens=nn.Embedding(3,2);self.layers=nn.ModuleList([nn.Linear(2,2),nn.Linear(2,2)]);self.norm=nn.LayerNorm(2)
 def forward(self):
  x=self.embed_tokens(torch.tensor([0,1]))
  for layer in self.layers:x=layer(x)
  return self.norm(x)
class Wrapper(nn.Module):
 def __init__(self):
  super().__init__();self.model=nn.Module();self.model.language_model=Language();self.model.visual=nn.Linear(2,2);self.lm_head=nn.Linear(2,3)
 @property
 def language_model(self):return self.model.language_model
 @property
 def visual(self):return self.model.visual
class Backbone(nn.Module):
 def __init__(self):super().__init__();self.model=Wrapper()
 set_trainable_parameters=methods['backbone']['set_trainable_parameters']
 set_frozen_modules_to_eval_mode=methods['backbone']['set_frozen_modules_to_eval_mode']
class Action(nn.Module):
 def __init__(self):
  super().__init__();self.config=types.SimpleNamespace(add_pos_embed=True)
  for name in ['state_encoder','action_encoder','action_decoder','model','vlln','vl_self_attention']:setattr(self,name,nn.Linear(2,2))
  self.position_embedding=nn.Embedding(3,2)
 set_trainable_parameters=methods['action']['set_trainable_parameters']
 set_frozen_modules_to_eval_mode=methods['action']['set_frozen_modules_to_eval_mode']
flags=['tune_llm','tune_visual','tune_projector','tune_diffusion_model','tune_vlln'];cases=[]
for values in itertools.product([False,True],repeat=5):
 for top in [0,1,2]:
  b=Backbone();a=Action();t=dict(zip(flags,values));t['tune_top_llm_layers']=top;b.set_trainable_parameters(t['tune_llm'],t['tune_visual'],top);a.set_trainable_parameters(t['tune_projector'],t['tune_diffusion_model'],t['tune_vlln']);b.train();a.train();b.set_frozen_modules_to_eval_mode();a.set_frozen_modules_to_eval_mode()
  rows=[{'name':'backbone.'+n,'requiresGrad':p.requires_grad} for n,p in b.named_parameters()]+[{'name':'action_head.'+n,'requiresGrad':p.requires_grad} for n,p in a.named_parameters()]
  cases.append({'tuning':t,'layers':2,'parameters':rows,'trainingModes':{'language':b.model.language_model.training,'vision':b.model.visual.training,**{n:getattr(a,n).training for n in ['state_encoder','action_encoder','action_decoder','model','vlln','vl_self_attention']}}})
b=Backbone();a=Action();b.set_trainable_parameters(False,False,0);a.set_trainable_parameters(True,True,True);unused=b.model.lm_head.weight.detach().clone();optim=torch.optim.AdamW(list(b.parameters())+list(a.parameters()),lr=.01,weight_decay=.1);x=b.model.language_model()+b.model.visual(torch.ones(2,2));x=a.vl_self_attention(a.vlln(x));x=a.state_encoder(x);x=a.action_encoder(x);x=a.model(x);x=a.action_decoder(x)+a.position_embedding(torch.tensor([0,1]));x.sum().backward();optim.step();assert b.model.lm_head.weight.grad is None and torch.equal(unused,b.model.lm_head.weight) and b.model.lm_head.weight not in optim.state
result={'revision':revision,'torch':torch.__version__,'sources':sources,'scope':'unmodified upstream tuning and frozen-eval methods on small structural PyTorch modules; not full-model output reference','cases':cases,'unusedHead':{'requiresGrad':b.model.lm_head.weight.requires_grad,'gradient':None,'updated':False,'optimizerStateAllocated':False}}
(root/'docs/groot-upstream-policy-v33.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'passed':True,'cases':len(cases),'torch':torch.__version__,'sources':sources,'unusedHead':result['unusedHead']},indent=2))
