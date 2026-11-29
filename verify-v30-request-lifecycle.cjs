const assert=require('node:assert/strict'),{C}=require('./verify-v18.cjs');let pending=[];
class DeferredWorker{postMessage(message){if(message.type!=='release-model')pending.push({worker:this,message});}terminate(){}}
async function main(){global.Worker=DeferredWorker;global.document={getElementById:()=>({textContent:'/* lifecycle transport */'})};require('./src/project-inference');
 const original={prompt:C.ModelProtocol.inferencePrompt,mask:C.NativeProject.maskLogits,external:C.NativeProject.external,decode:C.NativeProject.decode,describe:C.NativeTokenizer.describe};
 C.ModelProtocol.inferencePrompt=()=>({ids:[1],maxTokens:1,contextLength:8});C.NativeProject.maskLogits=x=>x;C.NativeProject.external=(_m,x)=>x;C.NativeProject.decode=()=>{throw Error('stale token reached decoder');};C.NativeTokenizer.describe=()=>({});
 const job={id:'run-1',model:'x',rows:[{id:'row'}],transformer:{architecture:{vocab_size:4},vocabulary:{model:'glm-5.3'}}},w={emit(){}},fresh=id=>({id,status:'READY',run:job.id,requests:[]});let p={deployment:fresh('service-1')};
 try{for(const state of ['replacement','stop']){const old=p.deployment,task=C.ProjectInference.predict(w,p,job,{});assert.equal(pending.length,1);if(state==='replacement')p.deployment=fresh('service-2');else old.status='STOPPED';const item=pending.shift();item.worker.onmessage({data:{key:item.message.key,result:{logits:[0,0,1,0],cache:{}}}});const r=await task;assert.equal(r.status,'FAILED');assert.match(r.error,/snapshot changed/);assert.equal(r.completionTokens,undefined);assert.equal(r.output,undefined);assert.equal(old.requests.at(-1),r);if(state==='replacement')assert.equal(p.deployment.requests.length,0);p.deployment=fresh('next-'+state);}
 console.log('PASS language Worker discards tokens after replacement and stop');
 }finally{Object.assign(C.ModelProtocol,{inferencePrompt:original.prompt});Object.assign(C.NativeProject,{maskLogits:original.mask,external:original.external,decode:original.decode});C.NativeTokenizer.describe=original.describe;delete global.Worker;delete global.document;}
}
if(require.main===module)main().catch(e=>{console.error(e.stack);process.exitCode=1;});module.exports={main};
