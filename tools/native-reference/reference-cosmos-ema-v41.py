"""Execute unmodified pinned EMA methods on CPU for rate/shift and frozen-state probes."""
from pathlib import Path
import ast, hashlib, json, os, types, typing, urllib.request
import numpy as np
import torch

root = Path(__file__).resolve().parents[2]
prior = json.loads((root/'docs/cosmos-ema-reference-v39.json').read_text(encoding='utf8'))
scope = {'torch':torch, 'Any':typing.Any, 'dt2lt':lambda value:value}
cache = root/'.test-artifacts/cosmos-ema-reference-v39'
sources = {}
for name, key in [('omni_mot_model.py','ema_beta'), ('dtensor_helper.py','DTensorFastEmaModelUpdater')]:
    meta = next(v for k,v in prior['sources'].items() if k.endswith('/'+name))
    path = cache/name
    if not path.exists():
        proxy = os.environ.get('MF_REFERENCE_PROXY')
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy})) if proxy else urllib.request.build_opener()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(opener.open(meta['url']).read())
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta['sha256'], name
    tree = ast.parse(data.decode('utf8'))
    node = next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==key)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),meta['url'],'exec'),scope)
    sources[name] = meta

class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.live = torch.nn.Parameter(torch.tensor([.3,-.2,.00001],dtype=torch.float32))
        self.frozen = torch.nn.Parameter(torch.tensor([.01234,-.001234,1.234],dtype=torch.float32),requires_grad=False)

cases = []
for rate in [.05,.1,.2]:
    for shift in [0,7]:
        src,target = Fixture(),Fixture()
        updater = scope['DTensorFastEmaModelUpdater']()
        updater.copy_to(src,target)
        exponent = float(np.roots([1,7,16-rate**-2,12-rate**-2]).real.max())
        dummy = types.SimpleNamespace(config=types.SimpleNamespace(ema=types.SimpleNamespace(iteration_shift=shift)),ema_exp_coefficient=exponent)
        initial,initial_frozen = src.live.tolist(),src.frozen.tolist()
        steps = []
        for n in range(8):
            with torch.no_grad():
                if n:src.live.add_(torch.tensor([.001,-.0002,.000001],dtype=torch.float32))
            beta = float(scope['ema_beta'](dummy,n))
            updater.update_average(src,target,beta=beta)
            steps.append({'iteration':n,'beta':beta,'regular':src.live.tolist(),'ema':target.live.tolist(),'frozenRegular':src.frozen.tolist(),'frozenEma':target.frozen.tolist()})
        cases.append({'rate':rate,'iterationShift':shift,'exponent':exponent,'initial':initial,'initialFrozen':initial_frozen,'steps':steps})
report = {'scope':'Unmodified pinned methods and foreach updates on CPU dense tensors; not CUDA/NCCL or complete native-model execution', 'revision':prior['revision'],'torch':torch.__version__,'sources':sources,'cases':cases}
(root/'docs/cosmos-ema-reference-v41.json').write_text(json.dumps(report,indent=2),encoding='utf8',newline='\n')
print(json.dumps({'cases':len(cases),'updates':sum(len(c['steps']) for c in cases),'torch':torch.__version__}))
