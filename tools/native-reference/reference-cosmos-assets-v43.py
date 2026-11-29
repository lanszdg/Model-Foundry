"""Pinned stage/alias facts and source-size CPU meta residency; no weight download."""
from pathlib import Path
import ast,hashlib,json,os,urllib.request,torch,transformers
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig,Qwen3VLTextConfig,Qwen3VLVisionConfig
assert transformers.__version__=='4.57.6'
root=Path(__file__).resolve().parents[2]
revision='a3fb34690e157972a9d04244c11b16022c9d6479'
cache=root/'.test-artifacts/cosmos-assets-v43';cache.mkdir(parents=True,exist_ok=True)
paths={'vision_sft_nano.py':'cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py','nano_model_config.py':'cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py','unified_mot.py':'cosmos_framework/model/generator/mot/unified_mot.py','reasoner.py':'cosmos_framework/configs/base/defaults/reasoner.py','qwen-base.json':'cosmos_framework/model/generator/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json','network.py':'cosmos_framework/model/generator/mot/cosmos3_vfm_network.py'}
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
sources={}
for name,path in paths.items():
    file=cache/name;url='https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+path
    if not file.exists():
        proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
        file.write_bytes(opener.open(url).read())
    sources[name]={'url':url,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
vision=ast.parse((cache/'vision_sft_nano.py').read_text(encoding='utf8'));nano=ast.parse((cache/'nano_model_config.py').read_text(encoding='utf8'));mot=ast.parse((cache/'unified_mot.py').read_text(encoding='utf8'))
def field(tree,key):
    for n in ast.walk(tree):
        if isinstance(n,ast.keyword) and n.arg==key:return n.value
        if isinstance(n,ast.Dict):
            for k,v in zip(n.keys,n.values):
                if isinstance(k,ast.Constant)and k.value==key:return v
    raise ValueError(key)
defaults=ast.literal_eval(field(vision,'defaults'));overrides={k:v for d in defaults if isinstance(d,dict)for k,v in d.items()}
assert overrides['override /vlm_config']is None and overrides['override /sound_tokenizer']is None
assert overrides['override /tokenizer']=='wan2pt2_tokenizer'
action=next(n.value.value for n in ast.walk(vision)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Subscript)and isinstance(t.slice,ast.Constant)and t.slice.value=='action_gen'for t in n.targets))
assert action is False and ast.literal_eval(field(nano,'sound_gen'))is False and ast.literal_eval(field(nano,'vision_gen'))is True
outer_tie=ast.literal_eval(field(nano,'tie_word_embeddings'))
ctor=next(n for n in ast.walk(nano)if isinstance(n,ast.Call)and isinstance(n.func,ast.Call)and any(isinstance(x,ast.Name)and x.id=='create_vlm_config'for x in n.func.args))
kwargs={k.arg:ast.literal_eval(k.value)for k in ctor.keywords if k.arg!='base_config'}
assert kwargs['tie_word_embeddings']is True and outer_tie is False
scope={'json':json,'torch':torch,'nn':torch.nn,'Qwen3VLConfig':Qwen3VLConfig,'Qwen3VLTextConfig':Qwen3VLTextConfig,'Qwen3VLVisionConfig':Qwen3VLVisionConfig,'CosineRouterConfig':type('CosineRouterConfig',(),{}),'AuxLossFreeLoadBalancingConfig':type('AuxLossFreeLoadBalancingConfig',(),{}),'lazy_instantiate':lambda value:value}
def execute(nodes,filename):
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),filename,'exec'),scope)
execute([next(n for n in mot.body if isinstance(n,ast.ClassDef)and n.name==name)for name in ['_MoTConfigBase','Qwen3VLMoTConfig']],sources['unified_mot.py']['url'])
reasoner=ast.parse((cache/'reasoner.py').read_text(encoding='utf8'));execute([next(n for n in ast.walk(reasoner)if isinstance(n,ast.FunctionDef)and n.name=='create_vlm_config')],sources['reasoner.py']['url'])
cfg=scope['create_vlm_config'](scope['Qwen3VLMoTConfig'].from_json_file(str(cache/'qwen-base.json')),**kwargs)
modeling_path=Path(transformers.__file__).parent/'modeling_utils.py';modeling=ast.parse(modeling_path.read_text(encoding='utf8'))
methods=[next(n for n in ast.walk(modeling)if isinstance(n,ast.FunctionDef)and n.name==name)for name in ['tie_embeddings_and_encoder_decoder','_tie_or_clone_weights']]
execute(methods,'transformers-4.57.6/modeling_utils.py')
class Probe(torch.nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;self.model=torch.nn.Module();self.model.embed_tokens=torch.nn.Embedding(8,4);self.lm_head=torch.nn.Linear(4,8,bias=False)
    def get_input_embeddings(self):return self.model.embed_tokens
    def get_output_embeddings(self):return self.lm_head
for name in ['tie_embeddings_and_encoder_decoder','_tie_or_clone_weights']:setattr(Probe,name,scope[name])
probe=Probe(cfg.full_config);probe.tie_embeddings_and_encoder_decoder();positive=Probe(cfg.full_config);positive.config.text_config.tie_word_embeddings=True;positive.tie_embeddings_and_encoder_decoder()
assert cfg.include_visual is False and cfg.vision_config is None
assert probe.lm_head.weight is not probe.model.embed_tokens.weight and positive.lm_head.weight is positive.model.embed_tokens.weight
live={'wrapperAttribute':cfg.tie_word_embeddings,'fullConfig':cfg.full_config.tie_word_embeddings,'effectiveTextConfig':cfg.full_config.text_config.tie_word_embeddings,'weightsDistinct':True,'uniqueElements':sum(p.numel()for p in probe.parameters()),'positiveControlShares':True,'positiveUniqueElements':sum(p.numel()for p in positive.parameters()),'transformers':transformers.__version__,'transformersSourceSha256':hashlib.sha256(modeling_path.read_bytes()).hexdigest(),'scope':'Unmodified wrapper/config setter and HF tying methods, real HF configs and small CPU Torch fixture; router metadata dependencies stubbed, no complete MoT class execution'}
cls=next(n for n in ast.walk(mot)if isinstance(n,ast.ClassDef)and n.name=='Qwen3VLTextForCausalLM')
tied=next(ast.literal_eval(n.value)for n in cls.body if isinstance(n,ast.AnnAssign)and n.target.id=='_tied_weights_keys');assert tied==['lm_head.weight']
network=ast.parse((cache/'network.py').read_text(encoding='utf8'));net_cls=next(n for n in network.body if isinstance(n,ast.ClassDef)and n.name=='Cosmos3VFMNetwork');init=next(n for n in net_cls.body if isinstance(n,ast.FunctionDef)and n.name=='__init__');assert any(isinstance(n,ast.Assign)and isinstance(n.value,ast.Name)and n.value.id=='language_model'and any(isinstance(t,ast.Attribute)and t.attr=='language_model'for t in n.targets)for n in ast.walk(init))
headers=json.loads((root/'.test-artifacts/source-asset-headers-v43.json').read_text(encoding='utf8'));groups={}
for t in headers['tensors']:
    name=t['shard'].split('/')[0];g=groups.setdefault(name,dict(tensors=0,elements=0,sourceBytes=0));g['tensors']+=1;g['elements']+=torch.Size(t['shape']).numel();g['sourceBytes']+=t['storageBytes']
common=root/'.test-artifacts/pytorch-fsdp-v42/common.py'
if not common.exists():
    common.parent.mkdir(parents=True,exist_ok=True);common.write_bytes(opener.open('https://raw.githubusercontent.com/pytorch/pytorch/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_common.py').read())
scope={'torch':torch}
node=next(n for n in ast.walk(ast.parse(common.read_text(encoding='utf8')))if isinstance(n,ast.FunctionDef)and n.name=='_chunk_with_empty')
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'pinned-pytorch-2.10/_fsdp_common.py','exec'),scope)
cases=[]
for world in [2,3,4,8]:
    ranks=[dict(rank=i,weights=0,gradients=0,optimizer=0,ema=0,paddingBytes=0)for i in range(world)]
    for t in headers['tensors']:
        asset=t['shard'].split('/')[0];name=t['name'];elements=torch.Size(t['shape']).numel()
        if asset=='vae':
            assert t['dtype']=='BF16'
            for r in ranks:r['weights']+=elements*2
            continue
        if asset!='transformer' or name.startswith(('action_','audio_')):continue
        parts=scope['_chunk_with_empty'](torch.empty(t['shape'],device='meta'),world,0)
        for r,part in zip(ranks,parts):
            padded=parts[0].numel();valid=part.numel();r['weights']+=padded*4;r['ema']+=padded*4;r['paddingBytes']+=(padded-valid)*4
            if name.startswith('proj_out.'):r['gradients']+=valid*4;r['optimizer']+=valid*8
    cases.append(dict(world=world,ranks=ranks))
output={'passed':True,'sourceRevision':revision,'inventoryRevision':headers['revision'],'inventoryDigest':headers['inventoryDigest'],'torch':torch.__version__,'sources':sources,'facts':{'externalVLM':overrides['override /vlm_config'],'soundTokenizer':overrides['override /sound_tokenizer'],'videoTokenizer':overrides['override /tokenizer'],'actionGeneration':action,'soundGeneration':False,'visionGeneration':True,'completeLanguageModelRetained':True,'includeVisual':False,'outerVLMMetadataTie':outer_tie,'constructorOverrideTie':kwargs['tie_word_embeddings'],'declaredTiedKeys':tied,'effectiveTieProbe':live},'assets':groups,'cases':cases,'scope':'Pinned source AST facts and raw safetensors header paths; original row helper on CPU meta tensors, output-head optimizer specialization including retained frozen untied text head. No full native model load, source weight-value equality or CUDA peak claim.'}
(root/'docs/cosmos-asset-reference-v43.json').write_text(json.dumps(output,indent=2),encoding='utf8',newline='\n')
print(json.dumps({'passed':True,'assets':groups,'worldSizes':[c['world']for c in cases],'effectiveTextTie':live['effectiveTextConfig']}))
