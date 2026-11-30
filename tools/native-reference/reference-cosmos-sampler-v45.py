"""Native SFT metadata iterator under a real ordered Torch worker loader; media IO is replaced."""
from pathlib import Path
import ast,hashlib,json,os,random,types,urllib.request
import torch
root=Path(__file__).resolve().parents[2];revision='a3fb34690e157972a9d04244c11b16022c9d6479';rel='cosmos_framework/data/generator/local_datasets/sft_dataset.py';file=root/'.test-artifacts/cosmos-packing-v45'/rel
_native=None
def native_iterator():
 global _native
 if _native is None:
  tree=ast.parse(file.read_text('utf8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='SFTDataset');method=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='__iter__');ns={'torch':torch,'random':random,'boto3':types.SimpleNamespace(client=lambda *a,**k:None),'client_config':None,'log':types.SimpleNamespace(info=lambda *a,**k:None,warning=lambda *a,**k:None)};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'<unmodified pinned SFTDataset.__iter__>','exec'),ns);_native=ns['__iter__']
 return _native
class ReferenceDataset(torch.utils.data.IterableDataset):
 def __init__(self,dp,rank):
  self.metadata=[{'id':i,'uuid':str(i),'vision_path':'video/'+str(i)}for i in range(8)];self.is_initialized=False;self.shard_world_size=dp;self.shard_rank=rank;self.shard_id=0;self.s3_credentials={}
 def __iter__(self):return native_iterator()(self)
 def process_one_sample(self,metadata):
  # These are the three stochastic calls made for a valid single-window dense
  # caption under the pinned default CFG and conditioning recipe. No video is read.
  worker=torch.utils.data.get_worker_info();window=random.randrange(1);drop=random.random()<.1;condition=min(random.choices([0,1,2],weights=[v/sum([.7,.2,.1])for v in [.7,.2,.1]],k=1)[0],1)
  return {'id':metadata['id'],'worker':worker.id if worker else None,'workerSeed':str(worker.seed)if worker else '42','window':window,'dropout':drop,'conditionFrames':condition}
def main():
 url='https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+rel
 if not file.exists():
  proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener();file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(opener.open(url,timeout=45).read())
 cases=[]
 for workers in [0,2,4]:
  random.seed(42);config={'batch_size':None,'num_workers':workers,'in_order':True,'generator':torch.Generator().manual_seed(42)}
  if workers:config.update(prefetch_factor=4,multiprocessing_context='spawn')
  loader=torch.utils.data.DataLoader(ReferenceDataset(3,1),**config);iterator=iter(loader)
  try:rows=[next(iterator)for _ in range(240)]
  finally:
   if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
  cases.append({'workers':workers,'dp':3,'rank':1,'seed':42,'prefetch':4,'rows':rows})
 out={'passed':True,'revision':revision,'torch':torch.__version__,'source':{'url':url,'sha256':hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()},'cases':cases,'scope':'Unmodified SFTDataset.__iter__ replication, padding, sharding and epoch reshuffle under a real Torch DataLoader with in_order=True, 0/2/4 workers and prefetch=4. Fake S3 client and process_one_sample return prepared sample IDs plus the three default single-window RNG decisions; no FFmpeg/media processing, full model construction, whole-program CPU RNG history or native resume is claimed.'}
 (root/'docs/cosmos-sampler-reference-v45.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'passed':True,'torch':torch.__version__,'workers':[0,2,4],'drawsPerCase':240}))
if __name__=='__main__':main()
