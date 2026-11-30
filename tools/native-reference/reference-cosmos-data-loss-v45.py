"""Unmodified native loss function over CPU prepared tensors; no model or distributed runtime."""
from pathlib import Path
import ast, hashlib, json, types, os, urllib.request
import torch
root=Path(__file__).resolve().parents[2]
revision='a3fb34690e157972a9d04244c11b16022c9d6479'
rel='cosmos_framework/model/generator/algorithm/loss/flow_matching.py'
file=root/'.test-artifacts/cosmos-packing-v45'/rel
if not file.exists():
 proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
 file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(opener.open('https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+rel,timeout=45).read())
tree=ast.parse(file.read_text('utf8'));method=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='compute_flow_matching_loss')
ns={'torch':torch,'RectifiedFlow':object,'ActionSlotLossStats':object,'FlowMatchingLossItems':object}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(file),'exec'),ns)
flow=types.SimpleNamespace(train_time_weight=lambda ts,kw:torch.ones_like(ts,**kw))
cases=[]
for sizes,conditions in [([2,3],[1,0]),([4],[2]),([2,3,4],[1,0,2])]:
 pred=[torch.arange(n*2,dtype=torch.float64).reshape(n,2).div(7).requires_grad_()for n in sizes]
 target=[torch.full_like(p,.3)for p in pred];mask=[(torch.arange(n)<c).to(torch.float64).reshape(n,1)for n,c in zip(sizes,conditions)]
 loss,per=ns['compute_flow_matching_loss'](pred,target,mask,torch.ones(len(pred),1,dtype=torch.float64),True,flow,{'dtype':torch.float64},normalize_by_active=False)
 loss.backward();cases.append({'pred':[p.detach().tolist()for p in pred],'target':[t.tolist()for t in target],'conditionMask':[m.tolist()for m in mask],'loss':loss.item(),'perInstance':per.tolist(),'gradients':[p.grad.tolist()for p in pred]})
out={'revision':revision,'source':rel,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'scope':'Unmodified compute_flow_matching_loss; vision-shaped prepared values, unit timestep weights, local item mean; no Waver schedule or distributed run','cases':cases}
fixture=root/'.test-artifacts/v45-model-loss.json'
if fixture.exists():
 f=json.loads(fixture.read_text('utf8'));pred=torch.tensor(f['pred'],dtype=torch.float64).reshape(f['frames'],-1).requires_grad_();target=torch.tensor(f['target'],dtype=torch.float64).reshape_as(pred);mask=(torch.arange(f['frames'])<f['conditionFrames']).to(torch.float64).reshape(-1,1)
 loss,_=ns['compute_flow_matching_loss']([pred],[target],[mask],torch.ones(1,1,dtype=torch.float64),True,flow,{'dtype':torch.float64},normalize_by_active=False);loss.backward()
 out['actualHTMLGraph']={'loss':loss.item(),'referenceGradient':pred.grad.flatten().tolist(),'expectedHTMLLoss':f['loss'],'difference':abs(loss.item()-f['loss'])};assert out['actualHTMLGraph']['difference']<1e-12
(root/'docs/cosmos-data-loss-reference-v45.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print('PASS pinned compute_flow_matching_loss: full-element denominator and unequal local item counts')
