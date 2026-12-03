"""Pinned entry mutations and rank-reseeded SFT iterator; no CUDA or upstream model loading."""
from pathlib import Path
import ast,contextlib,__future__,hashlib,io,json,os,random,re,types,urllib.request
import numpy as np
import torch
import omegaconf
from omegaconf import OmegaConf
root=Path(__file__).resolve().parents[2];revision='d41909aea0d36da07fed55755cda326150bc526f';cache=root/'.test-artifacts/cosmos-determinism-v48'
paths=['cosmos_framework/scripts/train.py','cosmos_framework/utils/misc.py','cosmos_framework/data/generator/local_datasets/sft_dataset.py','cosmos_framework/trainer/__init__.py','cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py']
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
for path in paths:
 file=cache/path
 if not file.exists():file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(opener.open('https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+path,timeout=45).read())
def execute(nodes,namespace):exec(compile(ast.Module(body=nodes,type_ignores=[]),'<unchanged upstream AST>','exec',flags=__future__.annotations.compiler_flag),namespace)
train=ast.parse((cache/paths[0]).read_text('utf8'));logs=[];logger=types.SimpleNamespace(info=lambda text,*a,**kw:logs.append(str(text)),warning=lambda text,*a,**kw:logs.append(str(text)));ns={'logging':logger,'os':os};execute([n for n in train.body if isinstance(n,ast.FunctionDef)and n.name in ['_setup_deterministic_env_and_backends','_apply_deterministic_config_overrides']],ns)
inputs=json.loads((root/'.test-artifacts/v48-deterministic-input.json').read_text('utf8'));configs=[]
for raw in inputs['configCases']:
 logs.clear();config=OmegaConf.create(raw);ns['_apply_deterministic_config_overrides'](config);matched=re.search(r'applied (\d+) dataloader override\(s\), (\d+) compile.enabled override',logs[-1]);assert matched,logs
 configs.append({'config':OmegaConf.to_container(config,resolve=True),'counts':{'dataloader':int(matched[1]),'compile':int(matched[2])}})
envs=[];names=['PYTHONHASHSEED','CUBLAS_WORKSPACE_CONFIG','FLASH_ATTENTION_DETERMINISTIC'];original={k:os.environ.get(k)for k in names}
for raw in inputs['envCases']:
 for key in names:os.environ.pop(key,None)
 os.environ.update(raw);logs.clear();calls=[];backend=types.SimpleNamespace(backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False,benchmark=True)),use_deterministic_algorithms=lambda **kw:calls.append(kw));ns['torch']=backend;ns['_setup_deterministic_env_and_backends']();envs.append({'values':{k:os.environ[k]for k in names if k in os.environ},'warningMissingHashSeed':any('PYTHONHASHSEED is not set'in s for s in logs),'backends':{'cudnn':{'deterministic':backend.backends.cudnn.deterministic,'benchmark':backend.backends.cudnn.benchmark},'deterministicAlgorithms':{'enabled':calls[0]['mode'],'warnOnly':calls[0]['warn_only']}}})
for key in names:
 os.environ.pop(key,None)
 if original[key]is not None:os.environ[key]=original[key]
misc=ast.parse((cache/paths[1]).read_text('utf8'));seed_ns={'random':random,'np':np,'torch':torch,'log':logger,'distributed':types.SimpleNamespace(get_rank=lambda:0)};execute([n for n in misc.body if isinstance(n,ast.FunctionDef)and n.name=='set_random_seed'],seed_ns)
tree=ast.parse((cache/paths[2]).read_text('utf8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='SFTDataset');iterator=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='__iter__');data_ns={'torch':torch,'random':random,'boto3':types.SimpleNamespace(client=lambda *a,**kw:None),'client_config':None,'log':logger};execute([iterator],data_ns)
class Dataset(torch.utils.data.IterableDataset):
 def __init__(self,rank,seed):self.metadata=[{'id':i,'uuid':str(i),'vision_path':'video/'+str(i)}for i in range(8)];self.is_initialized=False;self.shard_world_size=3;self.shard_rank=rank;self.shard_id=0;self.s3_credentials={};self.process_seed=seed+rank
 def __iter__(self):return data_ns['__iter__'](self)
 def process_one_sample(self,row):return{'id':row['id'],'worker':None,'workerSeed':'42','processSeed':self.process_seed,'window':random.randrange(1),'dropout':random.random()<.1,'conditionFrames':min(random.choices([0,1,2],[v/sum([.7,.2,.1])for v in [.7,.2,.1]],k=1)[0],1)}
sources=[]
for case in inputs['sources']:
 seed_ns['distributed'].get_rank=lambda:case['rank'];seed_ns['set_random_seed'](case['seed'],by_rank=True);loader=torch.utils.data.DataLoader(Dataset(case['rank'],case['seed']),batch_size=None,num_workers=0,prefetch_factor=None,persistent_workers=False);it=iter(loader);rows=[next(it)for _ in range(240)];sources.append({**case,'baseSeed':str(it._base_seed),'rows':rows})
experiment=ast.parse((cache/paths[4]).read_text('utf8'));assignment=next(n for n in experiment.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='vision_sft_nano'for t in n.targets));base=assignment.value.args[0]
def kw(node,key):return next(n.value for n in node.keywords if n.arg==key)
trainer=kw(base,'trainer');loader=kw(kw(base,'dataloader_train'),'dataloader');defaults={'trainerSeed':ast.literal_eval(kw(trainer,'seed')),'numWorkers':ast.literal_eval(kw(loader,'num_workers')),'prefetch':ast.literal_eval(kw(loader,'prefetch_factor')),'persistentWorkers':ast.literal_eval(kw(loader,'persistent_workers'))}
out={'passed':True,'revision':revision,'torch':torch.__version__,'omegaconf':omegaconf.__version__,'sources':{p:{'url':'https://github.com/NVIDIA/cosmos-framework/blob/'+revision+'/'+p,'sha256':hashlib.sha256((cache/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()}for p in paths},'experimentDefaults':defaults,'configCases':configs,'envCases':envs,'sourceCases':sources,'scope':'Unmodified entry mutation functions with real OmegaConf; Torch backend flags use a recording adapter. Unmodified set_random_seed and SFTDataset.__iter__ run with actual CPU Torch, NumPy and zero-worker DataLoader. S3/media IO and process_one_sample use a stochastic ID adapter. No complete model, GPU RNG or CUDA/NCCL equivalence is claimed.'}
(root/'docs/cosmos-determinism-reference-v48.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print('PASS official deterministic entry, rank reseed and zero-worker source references')
