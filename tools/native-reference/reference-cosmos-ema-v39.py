"""Read-only CPU reference for the next native FSDP/EMA implementation; no delivered EMA feature is claimed."""
from pathlib import Path
import ast,hashlib,json,os,sys,types,urllib.request
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'.test-artifacts/v17-python'))
import numpy as np,torch
from torch.distributed.fsdp import MixedPrecisionPolicy
revision='a3fb34690e157972a9d04244c11b16022c9d6479';cache=root/'.test-artifacts/cosmos-ema-reference-v39';cache.mkdir(parents=True,exist_ok=True)
paths=['cosmos_framework/model/generator/omni_mot_model.py','cosmos_framework/utils/generator/dtensor_helper.py','cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py','cosmos_framework/inference/common/args.py'];sources={};trees={}
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy}))if proxy else urllib.request.build_opener()
for path in paths:
 target=cache/path.split('/')[-1];url='https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+path
 if not target.exists():target.write_bytes(opener.open(url,timeout=60).read())
 raw=target.read_bytes();sources[path]={'url':url,'sha256':hashlib.sha256(raw).hexdigest()};trees[path]=ast.parse(raw.decode())
model=trees[paths[0]];cls=next(n for n in model.body if isinstance(n,ast.ClassDef)and n.name=='OmniMoTModel');beta=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='ema_beta');dtype=next(n for n in model.body if isinstance(n,ast.FunctionDef)and n.name=='_get_master_dtype_and_mp_policy');updater=next(n for n in trees[paths[1]].body if isinstance(n,ast.ClassDef)and n.name=='DTensorFastEmaModelUpdater')
scope={'torch':torch,'dt2lt':lambda tensor:tensor,'MixedPrecisionPolicy':MixedPrecisionPolicy,'PRECISION_TO_TORCH_DTYPE':{'bfloat16':torch.bfloat16,'float16':torch.float16,'float32':torch.float32}}
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),beta,dtype,updater],type_ignores=[]);exec(compile(ast.fix_missing_locations(module),'unmodified-cosmos-ema-methods','exec'),scope)
rates=[]
for rate in [.05,.1,.2]:
 exponent=float(np.roots([1,7,16-rate**-2,12-rate**-2]).real.max());dummy=types.SimpleNamespace(config=types.SimpleNamespace(ema=types.SimpleNamespace(iteration_shift=0)),ema_exp_coefficient=exponent);rates.append({'rate':rate,'exponent':exponent,'points':[{'iteration':n,'beta':float(scope['ema_beta'](dummy,n))}for n in [0,1,2,10,100,1000]]})
class Fixture(torch.nn.Module):
 def __init__(self):
  super().__init__();self.live=torch.nn.Parameter(torch.tensor([.3,-.2,.00001],dtype=torch.float32));self.frozen=torch.nn.Parameter(torch.tensor([.01234,-.001234,1.234],dtype=torch.float32),requires_grad=False)
src=Fixture();target=Fixture();worker=scope['DTensorFastEmaModelUpdater']();worker.copy_to(src,target);dummy=types.SimpleNamespace(config=types.SimpleNamespace(ema=types.SimpleNamespace(iteration_shift=0)),ema_exp_coefficient=rates[1]['exponent']);updates=[]
for n in range(6):
 with torch.no_grad():src.live.add_(torch.tensor([.001,-.0002,.000001],dtype=torch.float32))
 value=float(scope['ema_beta'](dummy,n));worker.update_average(src,target,beta=value);updates.append({'iteration':n,'beta':value,'regular':src.live.tolist(),'ema':target.live.tolist(),'frozenRegular':src.frozen.tolist(),'frozenEma':target.frozen.tolist()})
precision=[]
for inference in [False,True]:
 config=types.SimpleNamespace(parallelism=types.SimpleNamespace(enable_inference_mode=inference,fsdp_master_dtype='float32',fsdp_reduce_dtype=None));master,policy=scope['_get_master_dtype_and_mp_policy'](config,torch.bfloat16);precision.append({'inference':inference,'storedParameterDtype':str(master),'storedElementBytes':torch.empty((),dtype=master).element_size(),'computeDtype':str(policy.param_dtype)if policy else str(master),'reduceDtype':str(policy.reduce_dtype)if policy else None})
nano=next(n.value for n in trees[paths[2]].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='NANO_MODEL_CONFIG'for t in n.targets));parallel=next(k.value for k in nano.keywords if k.arg=='parallelism');master_default=ast.literal_eval(next(k.value for k in parallel.keywords if k.arg=='fsdp_master_dtype'));args=next(n for n in trees[paths[3]].body if isinstance(n,ast.ClassDef)and n.name=='CheckpointOverrides');export_default=ast.literal_eval(next(n.value for n in args.body if isinstance(n,ast.AnnAssign)and n.target.id=='use_ema_weights'));result={'scope':'Unmodified upstream methods on CPU dense tensors and a constructor-policy fixture; native runtime FSDP and EMA have not been implemented by this reference tool','revision':revision,'torch':torch.__version__,'sources':sources,'nativeNanoMasterDefault':master_default,'defaultExportUsesEma':export_default,'precision':precision,'rates':rates,'updates':updates};(root/'docs/cosmos-ema-reference-v39.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({'master':master_default,'exportEma':export_default,'precision':precision,'defaultExponent':rates[1]['exponent'],'betaAt1':rates[1]['points'][1]['beta']}))
