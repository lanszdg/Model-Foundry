"""Execute pinned SFT process/tokenize methods with decoded-frame/IO adapters; no FFmpeg or S3."""
from pathlib import Path
import ast, hashlib, json, os, random, tempfile, types, typing, urllib.request, __future__
import numpy as np
import torch
from transformers import PreTrainedTokenizerFast
root=Path(__file__).resolve().parents[2];rev='a3fb34690e157972a9d04244c11b16022c9d6479';cache=root/'.test-artifacts/cosmos-packing-v45'
paths=['cosmos_framework/data/generator/local_datasets/sft_dataset.py','cosmos_framework/model/generator/reasoner/qwen3_vl/utils.py','cosmos_framework/data/generator/utils.py']
proxy=os.environ.get('MF_REFERENCE_PROXY');opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}))if proxy else urllib.request.build_opener()
for rel in paths:
 file=cache/rel
 if not file.exists():file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(opener.open('https://raw.githubusercontent.com/NVIDIA/cosmos-framework/'+rev+'/'+rel,timeout=45).read())
tree=ast.parse((cache/paths[0]).read_text('utf8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='SFTDataset');nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_select_caption']+[n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name in ['process_one_sample','_tokenize_caption']]
nodes += [n for n in ast.parse((cache/paths[1]).read_text('utf8')).body if isinstance(n,ast.FunctionDef)and n.name=='tokenize_caption']
sizes={};size_node=next(n for n in ast.parse((cache/paths[2]).read_text('utf8')).body if isinstance(n,ast.AnnAssign)and n.target.id=='VIDEO_RES_SIZE_INFO');exec(compile(ast.Module(body=[size_node],type_ignores=[]),'<native resolution table>','exec'),sizes)
tokdir=root/'.test-artifacts/v16-evidence/cosmos3-nano';cfg=json.loads((tokdir/'tokenizer_config.json').read_text('utf8'));tok=PreTrainedTokenizerFast(tokenizer_file=str(tokdir/'tokenizer.json'),eos_token=cfg['eos_token'],pad_token=cfg['pad_token']);tok.chat_template=json.loads((tokdir/'chat_template.json').read_text('utf8'))['chat_template']
ns={'random':random,'np':np,'torch':torch,'tempfile':tempfile,'cast':typing.cast,'CAPTION_JSON_KEY':'caption_json','_DURATION_TEMPLATE':'The video is {duration:.1f} seconds long and is of {fps:.0f} FPS.','_RESOLUTION_TEMPLATE':'This video is of {height}x{width} resolution.','SequencePlan':lambda **kw:types.SimpleNamespace(**kw),'log':types.SimpleNamespace(warning=lambda *a,**kw:None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'<unmodified native SFT methods>','exec',flags=__future__.annotations.compiler_flag),ns)
fixtures=json.loads((root/'.test-artifacts/v45-preprocess-input.json').read_text('utf8'));results=[]
for f in fixtures:
 row=f['row'];profile=f['profile'];windows=[{'start_frame':w['start'],'end_frame':w['end']-1,'temporal_interval':w['interval'],'caption':w['caption']}for w in row['cosmosWindows']]
 metadata={'uuid':row['id'],'vision_path':'prepared/frames','width':row['frames'][0]['width'],'height':row['frames'][0]['height'],'aspect_ratio':row['cosmosAspectRatio'],'t2w_windows':windows}
 ns['download_from_s3']=lambda *a:b'decoded-frame-adapter';ns['get_video_metadata']=lambda _:dict(fps=row['fps'],total_frames=len(row['frames']))
 def decoded(_,scale_hw,num_threads):
  for i in range(len(row['frames'])):yield np.full((*scale_hw,3),i,dtype=np.uint8)
 ns['ffmpeg_decode_video']=decoded
 obj=types.SimpleNamespace(output_sizes=sizes['VIDEO_RES_SIZE_INFO']['256'],s3_client=None,num_video_frames=-1,temporal_compression_factor=4,conditioning_fps=-1,conditioning_fps_noise_std=0,caption_suffix='',cfg_dropout_keep_metadata=False,cfg_dropout_rate=profile['processor']['cfgDropout'],append_duration_fps_timestamps=True,append_resolution_info=True,max_caption_tokens=profile['processor']['maxCaptionTokens'],use_system_prompt=False,vlm_tokenizer=tok,conditioning_config={k:v/sum([.7,.2,.1])for k,v in enumerate([.7,.2,.1])})
 obj._tokenize_caption=types.MethodType(ns['_tokenize_caption'],obj);random.seed(f['seed']);ret=ns['process_one_sample'](obj,metadata)
 results.append({'seed':f['seed'],'window':ret['chunk_index'],'frameIndices':ret['video'][0,:,0,0].tolist(),'caption':ret['ai_caption'],'nativeIds':ret['text_token_ids'].tolist(),'conditionFrames':len(ret['sequence_plan'].condition_frame_indexes_vision),'width':ret['video'].shape[3],'height':ret['video'].shape[2]})
out={'revision':rev,'sources':{p:hashlib.sha256((cache/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()for p in paths},'scope':'Unmodified process_one_sample, _select_caption, _tokenize_caption, tokenize_caption; HF fast tokenizer; IO and FFmpeg adapters return prepared constant RGB frames, not a decoder/interpolation comparison','cases':results}
(root/'docs/cosmos-preprocess-reference-v45.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print('PASS pinned preprocessing method fixtures',len(results))
