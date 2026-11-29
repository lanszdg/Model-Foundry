"""Extract Linux/CPython 3.13 Cosmos training profiles from official frozen uv exports."""
from pathlib import Path
import hashlib,json,sys,tomllib
root=Path.cwd();sys.path.insert(0,str(root/'.test-artifacts/v17-python'))
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from packaging.markers import default_environment
revision='a3fb34690e157972a9d04244c11b16022c9d6479';folder=root/'.test-artifacts/cosmos-env-v37';project=tomllib.loads((folder/'pyproject.toml').read_text('utf8'));lock=tomllib.loads((folder/'uv.lock').read_text('utf8'))
env=default_environment();env.update({'python_version':'3.13','python_full_version':'3.13.0','implementation_version':'3.13.0','implementation_name':'cpython','platform_python_implementation':'CPython','platform_machine':'x86_64','sys_platform':'linux','platform_system':'Linux','os_name':'posix','extra':''})
all_nodes={}
for p in lock['package']:all_nodes.setdefault(canonicalize_name(p['name']),[]).append(p)
def requirements(text):
 out={}
 for line in text.splitlines():
  line=line.strip()
  if not line or line.startswith('#'):continue
  r=Requirement(line)
  if r.marker and not r.marker.evaluate(env):continue
  name=canonicalize_name(r.name);candidates=all_nodes.get(name,[])
  if r.url:
   commit=r.url.rsplit('@',1)[-1];candidates=[p for p in candidates if p.get('source',{}).get('git','').split('#')[-1]==commit]
  else:candidates=[p for p in candidates if r.specifier.contains(p['version'],prereleases=True)]
  if len(candidates)>1:
   source=project.get('tool',{}).get('uv',{}).get('sources',{}).get(r.name,{})
   if isinstance(source,dict) and source.get('index'):
    index=next(i['url'] for i in project['tool']['uv']['index'] if i['name']==source['index']);candidates=[p for p in candidates if p.get('source',{}).get('registry')==index]
   else:candidates=[p for p in candidates if p.get('source',{}).get('registry')=='https://pypi.org/simple']
  if len(candidates)!=1:raise RuntimeError((line,[(p['version'],p['source']) for p in candidates]))
  p=candidates[0];assert name not in out or out[name]['version']==p['version'];out[name]={'version':p['version'],'source':p['source'],'dependencies':p.get('dependencies',[])}
 return out
profiles={};catalog={}
for group,cuda in [('cu128-train','12.8'),('cu130-train','13.0')]:
 name='cosmos-'+group;source=root/f'.test-artifacts/cosmos-{group[:5]}-v37.txt';text=source.read_text('utf8');packages=requirements(text);packages['cosmos-framework']={'version':project['project']['version'],'source':{'git':f'https://github.com/NVIDIA/cosmos-framework?rev={revision}#{revision}'},'dependencies':[]}
 for key,p in packages.items():
  deps={}
  for d in p['dependencies']:
   dep=canonicalize_name(d['name'])
   if dep in packages and ('version' not in d or Version(d['version'])==Version(packages[dep]['version'])):deps[dep]=''
  # Resolved edges record graph presence; only manifest constraints below claim version bounds.
  catalog.setdefault(key,{})[p['version']]={'requires':{},'resolvedDependencies':sorted(deps),'source':p['source']}
 package_versions={n:p['version'] for n,p in packages.items()};origins={n:p['source'] for n,p in packages.items()};payload={'id':name,'group':group,'extra':'train','python':'3.13','pythonRequirement':'==3.13.*','platform':'linux-x86_64','cuda':cuda,'frameworkVersion':project['project']['version'],'uvVersion':'0.11.29','revision':revision,'packages':package_versions,'origins':origins,'exportSha256':hashlib.sha256(text.encode()).hexdigest()};payload['lockDigest']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest();profiles[name]=payload
base_requires={}
for spec in project['project']['dependencies']:
 r=Requirement(spec)
 if not r.marker or r.marker.evaluate(env):base_requires[canonicalize_name(r.name)]=str(r.specifier)
base_requires['numpy']='>=2.0.0,<2.3';catalog['cosmos-framework']['1.2.2']['requires']=base_requires
# This package's primary metadata is pinned separately by the reference capture below.
for version,item in catalog.get('transformers',{}).items():item['requires']={'huggingface-hub':'>=0.34.0,<1.0','tokenizers':'>=0.22.0,<=0.23.0','numpy':'>=1.17'}
result={'schema':1,'checkedAt':'2026-11-30','revision':revision,'source':f'https://github.com/NVIDIA/cosmos-framework/tree/{revision}','pyprojectSha256':hashlib.sha256((folder/'pyproject.toml').read_bytes()).hexdigest(),'uvLockSha256':hashlib.sha256((folder/'uv.lock').read_bytes()).hexdigest(),'exporter':'uv 0.11.29 export --frozen --no-dev --extra=train --group=<group> --no-hashes --no-emit-project','targetEnvironment':env,'profiles':profiles,'packageIndex':catalog,'dependencyCoverage':'Full selected frozen-export package set and resolved graph; version validation covers direct framework constraints and captured Transformers base constraints, not all wheel metadata.'}
(root/'src/cosmos-environment-assets.js').write_text('(function(root){root.FoundryCore.CosmosEnvironmentAssets='+json.dumps(result,ensure_ascii=False,separators=(',',':'))+';})(globalThis);\n',encoding='utf8')
(root/'docs/cosmos-environment-source-v37.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ['profiles','packageIndex']}|{'profiles':{k:{'group':v['group'],'cuda':v['cuda'],'python':v['python'],'packages':len(v['packages']),'lockDigest':v['lockDigest'],'critical':{n:v['packages'][n] for n in ['cosmos-framework','torch','transformers','numpy','uv','transformer-engine','triton','torchao','torchvision','torchcodec']}} for k,v in profiles.items()}},ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:{'packages':len(v['packages']),'torch':v['packages']['torch'],'transformers':v['packages']['transformers'],'numpy':v['packages']['numpy']} for k,v in profiles.items()}))
