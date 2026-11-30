"""Run pinned, unchanged parser AST; no Cosmos imports, distributed store or GPU launch."""
from pathlib import Path
import argparse,ast,contextlib,hashlib,io,json,os,urllib.request
from enum import Enum

root=Path(__file__).resolve().parents[2];cache=root/'.test-artifacts/cosmos-launch-v47';cache.mkdir(parents=True,exist_ok=True)
revision='a3fb34690e157972a9d04244c11b16022c9d6479'
urls={'train.py':f'https://raw.githubusercontent.com/NVIDIA/cosmos-framework/{revision}/cosmos_framework/scripts/train.py','torchrun.py':'https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/distributed/run.py','argparse_util.py':'https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/distributed/argparse_util.py','binding.py':'https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/torch/numa/binding.py'}
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
for name,url in urls.items():
 if not(cache/name).exists():(cache/name).write_bytes(opener.open(url,timeout=45).read())
for key in list(os.environ):
 if key.startswith('PET_'):del os.environ[key]
ns={'ArgumentParser':argparse.ArgumentParser,'REMAINDER':argparse.REMAINDER,'Enum':Enum};enum=next(n for n in ast.parse((cache/'binding.py').read_text('utf8')).body if isinstance(n,ast.ClassDef)and n.name=='AffinityMode');exec(compile(ast.Module(body=[enum],type_ignores=[]),'<pinned affinity enum>','exec'),ns);ns['_AffinityMode']=ns['AffinityMode'];exec(compile((cache/'argparse_util.py').read_text('utf8'),'<pinned parser actions>','exec'),ns);tree=ast.parse((cache/'torchrun.py').read_text('utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='get_args_parser');exec(compile(ast.Module(body=[fn],type_ignores=[]),'<pinned torchrun parser>','exec'),ns)
tree=ast.parse((cache/'train.py').read_text('utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main');statements=[]
for n in fn.body:
 if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='args'for t in n.targets):break
 statements.append(n)
train_ns={'argparse':argparse};exec(compile(ast.Module(body=statements,type_ignores=[]),'<unchanged Cosmos parser declarations>','exec'),train_ns)
cases=json.loads((root/'.test-artifacts/v47-cli-input.json').read_text('utf8'));results=[]
for args in cases:
 try:
  with contextlib.redirect_stderr(io.StringIO()):
   run=ns['get_args_parser']().parse_args(args);train=train_ns['parser'].parse_args(run.training_script_args)
  results.append({'ok':True,'launch':{'nnodes':run.nnodes,'nproc':run.nproc_per_node,'standalone':run.standalone,'backend':run.rdzv_backend,'endpoint':run.rdzv_endpoint,'masterAddr':run.master_addr,'masterPort':str(run.master_port),'nodeRank':str(run.node_rank),'maxRestarts':str(run.max_restarts),'module':run.module},'train':{'file':train.sft_toml,'dryrun':train.dryrun,'deterministic':train.deterministic,'debugger':train.attach_vscode_debugger,'extra':train.opts}})
 except SystemExit as error:results.append({'ok':False,'exitCode':error.code})
out={'passed':True,'revision':revision,'torchSourceTag':'v2.10.0','scope':'Pinned parser declarations and torchrun get_args_parser AST unchanged; pinned argparse_util supplies parser actions; no model/distributed execution, environment-default overrides or abbreviation coverage','sources':{name:{'url':url,'sha256':hashlib.sha256((cache/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()}for name,url in urls.items()},'cases':results}
(root/'docs/cosmos-launch-reference-v47.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print('PASS official parser reference',len(results))
