"""Pinned native cost and packing-loop references on CPU; no dataloader workers or video IO."""
from pathlib import Path
import ast,collections,hashlib,json,math,os,random,sys,types,urllib.request
import torch
root=Path(__file__).resolve().parents[2];revision='a3fb34690e157972a9d04244c11b16022c9d6479';cache=root/'.test-artifacts/cosmos-packing-v45'
paths=['cosmos_framework/data/generator/sample_token_counter.py','cosmos_framework/data/generator/joint_dataloader.py','cosmos_framework/configs/base/defaults/model_config.py','cosmos_framework/data/generator/drop_sample_contract.py']
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener();sources={}
for path in paths:
 file=cache/path;file.parent.mkdir(parents=True,exist_ok=True);url='https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+revision+'/'+path
 if not file.exists():file.write_bytes(opener.open(url,timeout=45).read())
 sources[path]={'url':url,'sha256':hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
counter_tree=ast.parse((cache/paths[0]).read_text('utf8'));joint=ast.parse((cache/paths[1]).read_text('utf8'));counter=next(n for n in counter_tree.body if isinstance(n,ast.ClassDef)and n.name=='SampleTokenCounter');cls=next(n for n in joint.body if isinstance(n,ast.ClassDef)and n.name=='JointDataLoader');packing=next(n for n in joint.body if isinstance(n,ast.ClassDef)and n.name=='PackingDataLoader')
drop_tree=ast.parse((cache/paths[3]).read_text('utf8'));drop_key=next(ast.literal_eval(n.value)for n in drop_tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='DROP_SAMPLE_KEY'for t in n.targets))
ns={'torch':torch,'math':math,'deque':collections.deque,'Mapping':dict,'Any':object,'log':types.SimpleNamespace(error=lambda *a,**k:None),'DROP_SAMPLE_KEY':drop_key,'ACTION_SAMPLER_DROPPED_DRAW_COUNT_KEY':'action_sampler_dropped_draw_count','_BATCH_TIMING_KEYS':set()}
nodes=[counter]+[n for n in joint.body if isinstance(n,ast.FunctionDef)and n.name in ['_drop_marker_to_bool','_sample_should_drop','_extend_action_sampler_draw_counts']]
methods=[n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name in ['_compute_sample_cost','_sample_fits','_projected_iteration_sec','_update_output_batch']]+[n for n in packing.body if isinstance(n,ast.FunctionDef)and n.name=='__iter__']
code=ast.Module(body=nodes+methods,type_ignores=[]);exec(compile(ast.fix_missing_locations(code),'<unmodified pinned packing methods>','exec',flags=__import__('__future__').annotations.compiler_flag),ns)
def counter_object():
 c=ns['SampleTokenCounter'].__new__(ns['SampleTokenCounter'])
 for k,v in dict(tokenizer_spatial_compression_factor=16,tokenizer_temporal_compression_factor=4,patch_spatial=2,uniae_chunk_frames=None,uniae_pad_frames=None,lidar_spatial_compression=None,lidar_temporal_compression_factor=None,radar_spatial_compression=None,radar_temporal_compression_factor=None,sound_latent_fps=0,audio_sample_rate=48000).items():setattr(c,k,v)
 return c
costs=[]
for caption,h,w,t in [(0,32,32,1),(17,256,256,5),(5,240,272,9),(4,17,16,2),(0,8,8,1)]:
 sample={'text_token_ids':[torch.empty(caption,dtype=torch.long)],'video':[torch.empty((3,t,h,w),device='meta')]};u,g=counter_object()._compute_token_split_per_sample(sample);costs.append({'sample':{'textTokens':caption,'media':[{'width':w,'height':h,'frames':t}]},'expected':{'understanding':u,'generation':g,'total':u+g}})
cases=[]
for name,prices,cap,count,lookahead,drop in [('lookahead',[9,10,5,4],16,None,10,[]),('lookahead-one',[9,10,5,4],16,None,1,[]),('exact-ceiling',[16,8,8,4],16,None,10,[]),('sample-and-token',[8,7,5,12],100,2,10,[]),('marked-drop',[8,7,5,12],24,None,10,[1]),('all-oversized',[16,17],16,None,10,[])]:
 c=counter_object();c.max_sequence_length=cap;c.max_samples_per_batch=count;c.iteration_time_budget=None;c.dataloader_list=[types.SimpleNamespace(dataset_name='video')];c.dataset_name_list=['video'];c.lookahead_limits=[lookahead];c.buffers=[collections.deque()];c.global_id=0;c._FLATTEN_LIST_KEYS={'image_size'};source=[]
 for i,n in enumerate(prices):source.append({'id':str(i),'text_token_ids':[torch.empty(n-4,dtype=torch.long)],'video':[torch.empty((3,1,32,32),device='meta')],drop_key:i in drop})
 cursor=[0]
 def draw(_):
  if c.buffers[0]:return c.buffers[0].popleft()
  if cursor[0]>=len(source):raise StopIteration
  x=source[cursor[0]];cursor[0]+=1;return x
 c._get_next_sample=draw;c._log_drop_sample=lambda *a:None
 for n in ['_compute_sample_cost','_sample_fits','_projected_iteration_sec','_update_output_batch']:setattr(c,n,types.MethodType(ns[n],c))
 batches=[]
 for batch in ns['__iter__'](c):batches.append({'ids':batch['id'],'tokens':batch['_num_tokens'],'dropped':batch['_dropped_count'],'drawn':cursor[0],'buffered':[x['id']for x in c.buffers[0]]})
 cases.append({'name':name,'prices':prices,'maxTokens':cap,'maxSamples':count,'lookahead':lookahead,'drop':drop,'batches':batches,'finalDrawn':cursor[0]})
randoms=[]
for seed in [0,42,6909045637428952499,4294967295,-7]:
 r=random.Random(seed);xs=[r.random()for _ in range(5)];bounds=[1,2,3,8,16,31,4096];below=[r.randrange(n)for n in bounds];shuffled=list(range(20));r.shuffle(shuffled);state=r.getstate()[1];randoms.append({'seed':str(seed),'randoms':xs,'bounds':bounds,'below':below,'shuffled':shuffled,'state':{'words':list(state[:-1]),'index':state[-1]}})
loader_seeds=[]
for seed in [0,42,4294967295,-7]:
 gen=torch.Generator().manual_seed(seed);loader_seeds.append({'seed':seed,'base':str(torch.empty((),dtype=torch.int64).random_(generator=gen).item())})
config=ast.parse((cache/paths[2]).read_text('utf8'));default=next(n.value.value for n in ast.walk(config)if isinstance(n,ast.AnnAssign)and isinstance(n.target,ast.Name)and n.target.id=='loss_reduction_mode');assert default=='local_item_mean'
out={'passed':True,'revision':revision,'sources':sources,'torch':torch.__version__,'costs':costs,'packing':cases,'pythonRandom':randoms,'loaderSeeds':loader_seeds,'lossReductionDefault':default,'scope':'Unmodified native SampleTokenCounter cost methods, packing iterator, fit predicate, output accumulator; explicit in-memory prepared-media fixtures replace worker construction and video IO. Python random and isolated Torch CPU loader seed draws are real. This does not execute S3/FFmpeg, multi-camera/UniAE, action/audio, full model training or native checkpoint restoration.'}
(root/'docs/cosmos-packing-reference-v45.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({'passed':True,'costFixtures':len(costs),'packingCases':len(cases),'randomSeeds':len(randoms),'torch':torch.__version__}))
