"""CPU FSDP2 row chunks and padded backing storage from pinned PyTorch helper code."""
from pathlib import Path
import ast,hashlib,json,typing,urllib.request,torch

root=Path(__file__).resolve().parents[2]
cache=root/'.test-artifacts/pytorch-fsdp-v42'
cache.mkdir(parents=True,exist_ok=True)
revision='449b1768410104d3ed79d3bcfe4ba1d65c7f22c0'
for local,remote in [('common','_fsdp_common'),('param','_fsdp_param'),('fully-shard','_fully_shard'),('state','_fsdp_state'),('param-group','_fsdp_param_group'),('collectives','_fsdp_collectives')]:
    path=cache/(local+'.py')
    if not path.exists():
        path.write_bytes(urllib.request.urlopen('https://raw.githubusercontent.com/pytorch/pytorch/'+revision+'/torch/distributed/fsdp/_fully_shard/'+remote+'.py').read())
source=(cache/'common.py').read_text(encoding='utf8')
scope={'torch':torch}
for name in ['_chunk_with_empty','_get_dim_chunked_size']:
    node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'pytorch-2.10.0/_fsdp_common.py','exec'),scope)
cases=[]
for shape in [[5],[3],[7,3],[5,4],[2,6],[16,6],[11,5],[3,2,2]]:
    for world in [1,2,3,4,8]:
        full=torch.arange(torch.Size(shape).numel(),dtype=torch.float32).reshape(shape)/10
        chunks=scope['_chunk_with_empty'](full,world,0)
        parts=[]
        for rank,chunk in enumerate(chunks):
            size=scope['_get_dim_chunked_size'](chunk,full.size(),0)
            # This is the same pre-pad/narrow sequence as _init_sharded_param lines 386–407.
            backing=full.new_zeros(chunks[0].size())
            if chunk.numel():backing.narrow(0,0,chunk.size(0)).copy_(chunk)
            local=backing.narrow(0,0,size[0])
            parts.append({'rank':rank,'localShape':list(size),'paddedShape':list(backing.shape),'local':local.reshape(-1).tolist(),'backing':backing.reshape(-1).tolist(),'backingBytes':backing.untyped_storage().nbytes(),'localElements':local.numel(),'paddingElements':backing.numel()-local.numel()})
        cases.append({'shape':shape,'world':world,'full':full.reshape(-1).tolist(),'parts':parts})
meta={'revision':'449b1768410104d3ed79d3bcfe4ba1d65c7f22c0','scope':'Unmodified pinned row chunk/shape helpers and pinned pre-pad/narrow tensor sequence on CPU; not CUDA collective execution','torch':torch.__version__,'sources':{name:hashlib.sha256((cache/name).read_bytes()).hexdigest()for name in ['common.py','param.py','fully-shard.py','state.py','param-group.py','collectives.py']},'cases':cases}
(root/'docs/fsdp-shard-reference-v42.json').write_text(json.dumps(meta,indent=2),encoding='utf8',newline='\n')
print(json.dumps({'cases':len(cases),'rankParts':sum(len(c['parts'])for c in cases),'torch':torch.__version__}))

# Full source dimensions on meta tensors: no official weight download or GPU allocation.
inventory=root/'.test-artifacts/fsdp-source-inventory-v42.json'
if inventory.exists():
    data=json.loads(inventory.read_text(encoding='utf8'));ledger=[]
    for world in [2,3,4,8]:
        rows=[dict(rank=i,weights=0,gradients=0,optimizer=0,ema=0,paddingBytes=0)for i in range(world)]
        for t in data['tensors']:
            if t['role']=='inactive' or t.get('alias'):continue
            if t['name'].startswith(('vae.','vae/','video_tokenizer.')):
                for r in rows:r['weights']+=t['elements']*2
                continue
            if t['category']!='parameter':continue
            full=torch.empty(t['shape'],device='meta');parts=scope['_chunk_with_empty'](full,world,0)
            for r,part in zip(rows,parts):
                padded=parts[0].numel();valid=part.numel();r['weights']+=padded*4;r['ema']+=padded*4;r['paddingBytes']+=(padded-valid)*4
                if t['role']=='trainable' and not t['frozen']:r['gradients']+=valid*4;r['optimizer']+=valid*8
        ledger.append(dict(world=world,ranks=rows))
    output={'passed':True,'revision':revision,'inventoryDigest':data['spec']['inventoryDigest'],'scope':'Full source tensor shapes using unmodified pinned chunk helper on CPU meta tensors, FP32 padded parameter/EMA backing and unpadded optimizer views; no GPU timing claim','cases':ledger}
    (root/'docs/fsdp-capacity-reference-v42.json').write_text(json.dumps(output,indent=2),encoding='utf8',newline='\n')
    print(json.dumps({'fullInventoryCases':len(ledger),'inventoryDigest':output['inventoryDigest']}))
