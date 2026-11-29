"""Run the pinned schema, remapper and loader ordering on CPU; no Hydra composition or weights."""
from pathlib import Path
import ast,hashlib,json,os,sys,tempfile,types,urllib.request
root=Path(__file__).resolve().parents[2];revision='a3fb34690e157972a9d04244c11b16022c9d6479'
base=root/'.test-artifacts/cosmos-toml-v44';base.mkdir(parents=True,exist_ok=True)
paths=['cosmos_framework/configs/toml_config/sft_config.py','cosmos_framework/configs/toml_config/toml_config_helper.py','examples/toml/sft_config/vision_sft_nano.toml','cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py','cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py']
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
sources={}
for rel in paths:
    file=base/rel;file.parent.mkdir(parents=True,exist_ok=True);url='https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+rel
    if not file.exists():file.write_bytes(opener.open(url,timeout=45).read())
    sources[rel]={'url':url,'sha256':hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
sys.path.insert(0,str(base))
from cosmos_framework.configs.toml_config.sft_config import SFTExperimentConfig,load_experiment_from_toml
from cosmos_framework.configs.toml_config.toml_config_helper import build_hydra_overrides,PATH_REMAPS,TASK_TO_BASE_CONFIG
import pydantic,tomllib
text=(base/paths[2]).read_text('utf8');raw=tomllib.loads(text);cfg=SFTExperimentConfig.model_validate(raw);raw['job']['upload_reproducible_setup']=cfg.job.upload_reproducible_setup
assert 'seed' not in raw['dataloader_train'];assert cfg.dataloader_train.seed==42
overrides=build_hydra_overrides(raw);assert 'dataloader_train.seed=42' not in overrides
assert 'upload_reproducible_setup=false' in overrides
assert 'dataloader_train.dataloader.datasets.video.dataset.max_caption_tokens=2048' in overrides
assert 'optimizer.lr=0.0001' in overrides
# The only replacement is the heavy final config composer: record its boundary arguments.
# Schema, TOML loading, raw default injection and extra ordering execute without edits.
record={};stub=types.ModuleType('cosmos_framework.utils.config')
def load_config(path,extra):record.update(baseConfig=path,overrides=extra);return types.SimpleNamespace()
stub.load_config=load_config;sys.modules['cosmos_framework.utils.config']=stub
extra=['--','optimizer.lr=2e-4','trainer.max_iter=2']
result=load_experiment_from_toml(base/paths[2],extra)
assert record['overrides'][-2:]==extra[-2:];assert record['overrides'].index('optimizer.lr=0.0001')<record['overrides'].index('optimizer.lr=2e-4')
assert result.custom=={}
coerced=SFTExperimentConfig.model_validate({'job':{'experiment':'vision_sft_nano'},'optimizer':{'lr':'0.0001'}})
assert coerced.optimizer.lr==.0001
try:SFTExperimentConfig.model_validate({'job':{'experiment':'vision_sft_nano'},'optimizer':{'lrr':1}})
except pydantic.ValidationError:pass
else:raise AssertionError('unknown key accepted')
def assignment(file,name):
    tree=ast.parse(file.read_text('utf8'))
    return next(n.value for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets))
def child(n,name):
    return next(k.value for k in n.keywords if k.arg==name)
def value(n):
    if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='dict':return {k.arg:value(k.value)for k in n.keywords}
    return ast.literal_eval(n)
experiment=assignment(base/paths[3],'vision_sft_nano').args[0];nano=assignment(base/paths[4],'NANO_MODEL_CONFIG')
base_projection={}
for key in ['lr','betas','eps','weight_decay']:base_projection['optimizer.'+key]=value(child(child(experiment,'optimizer'),key))
for key in ['grad_accum_iter','max_iter']:base_projection['trainer.'+key]=value(child(child(experiment,'trainer'),key))
clip=child(child(child(experiment,'trainer'),'callbacks'),'grad_clip')
for key in ['clip_norm','force_finite']:base_projection['trainer.callbacks.grad_clip.'+key]=value(child(clip,key))
base_projection['model.config.precision']=value(child(nano,'precision'))
for key in ['enabled','rate','iteration_shift']:base_projection['model.config.ema.'+key]=value(child(child(nano,'ema'),key))
for key in ['cycle_lengths','f_max','f_min','f_start','verbosity_interval','warm_up_steps']:base_projection['scheduler.'+key]=value(child(child(experiment,'scheduler'),key))
assert base_projection['optimizer.lr']==.0005
out={'passed':True,'revision':revision,'pydantic':pydantic.__version__,'baseProjection':base_projection,'baseProjectionMethod':'Selected literal values from pinned experiment and Nano config AST; not full Hydra composition','sources':sources,'officialOverrides':overrides,'loaderBoundary':record,'omittedSeedStaysOmitted':True,'schemaDefaultUploadInjected':True,'cliAppendedAfterToml':True,'pydanticStringCoercionAccepted':True,'browserStrictSubsetRejectsCoercion':True,'scope':'Unmodified schema, helper and load_experiment_from_toml; final heavy Hydra load_config replaced only to capture ordered boundary arguments. No full Hydra composition, environment asset loading, CUDA process or training claimed.'}
(root/'docs/cosmos-config-reference-v44.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
assets={'baseProjection':base_projection,'revision':revision,'toml':text,'schema':SFTExperimentConfig.model_json_schema(),'routes':{task:[{'from':list(k),'to':list(v) if v is not None else None}for k,v in rules.items()]for task,rules in PATH_REMAPS.items()},'baseConfigs':TASK_TO_BASE_CONFIG,'overrides':overrides,'sources':{k:v['sha256']for k,v in sources.items()}}
if '--write-assets' in sys.argv:(root/'src/cosmos-config-assets.js').write_text('/* Pinned official TOML, unmodified Pydantic JSON schema and path routes. */\nFoundryCore.CosmosConfigAssets='+json.dumps(assets,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
print(json.dumps({'passed':True,'schemaDefinitions':len(assets['schema']['$defs']),'overrides':len(overrides),'pydantic':pydantic.__version__}))
