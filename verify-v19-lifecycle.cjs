const assert=require('node:assert/strict'),{C}=require('./verify-v18.cjs');
for(const f of ['vendor/mujoco-assets','vendor/mujoco','native-mujoco','robot-world','robot-data'])require('./src/'+f);
const workers=[],pending=[],tick=()=>new Promise(r=>setImmediate(r));let checks=0;
class DeferredWorker{constructor(){workers.push(this);}postMessage(m){if(m.type!=='release-model')pending.push({worker:this,message:m});}terminate(){}}
function respond(){const {worker,message}=pending.shift();worker.onmessage({data:{key:message.key,result:{type:'action',values:[.5,0,0,0,0,0,1]}}});return message;}
async function main(){await C.NativeMuJoCo.prepare();const R=C.RobotWorld;
 global.Worker=DeferredWorker;global.document={getElementById:()=>({textContent:'/* deferred transport for lifecycle checks */'})};require('./src/project-inference');
 const original=C.ModelProtocol.inferenceSpec;C.ModelProtocol.inferenceSpec=()=>({});
 const initial=R.environment(),row={id:'native-0',state:R.observe(initial),robot:{protocol:R.protocol,initial:JSON.parse(JSON.stringify(initial)),controlDt:.05}},job={id:'run-1',network:{config:{schema:3}},rows:[row]},world={state:{clock:0,modelLab:{projects:[]}},emit(){}},fresh=()=>({status:'READY',run:job.id,requests:[],robotRecord:row.id,robotState:R.environment(4,{position:[.8,.8,.3]})});let p={id:'project-lifecycle',deployment:fresh()};world.state.modelLab.projects=[p];
 try{
  const a=C.ProjectInference.predict(world,p,job,{}),b=C.ProjectInference.predict(world,p,job,{});await tick();assert.equal(pending.length,1,'one control inference at a time');respond();await a;await tick();assert.equal(pending.length,1);assert.deepEqual(pending[0].message.row.state,R.observe(p.deployment.robotState),'next inference sees the previous applied action');respond();await b;assert(Math.abs(p.deployment.robotState.time-.1)<1e-9);checks+=3;
  const old=p.deployment,c=C.ProjectInference.predict(world,p,job,{}),d=C.ProjectInference.predict(world,p,job,{});await tick();old.status='STOPPED';p.deployment={...fresh(),run:'new-run'};const replacement=JSON.stringify(p.deployment.robotState);respond();const first=await c;await tick();assert.equal(first.status,'FAILED');assert.equal(pending.length,0,'queued old request must not dispatch after service replacement');const second=await d;assert.equal(second.status,'FAILED');assert.equal(JSON.stringify(p.deployment.robotState),replacement,'replacement scene stays untouched');checks+=4;
  p.deployment=fresh();const same=p.deployment,e=C.ProjectInference.predict(world,p,job,{});await tick();p.deployment=fresh();const unchanged=JSON.stringify(p.deployment.robotState);respond();assert.equal((await e).status,'FAILED','new service instance with same run still rejects old action');assert.equal(JSON.stringify(p.deployment.robotState),unchanged);assert.equal(same.requests.at(-1).status,'FAILED');checks+=3;
  await assert.rejects(()=>C.ProjectInference.predict(world,p,job,{recordId:'unknown-record'}),/Unknown record ID/);checks++;
  console.log('PASS: '+checks+' native serving serialization, cancellation and scene ownership checks');
 }finally{C.ModelProtocol.inferenceSpec=original;delete global.Worker;delete global.document;R.disposeAll();}
}
if(require.main===module)main().catch(e=>{console.error(e.stack);process.exitCode=1;});module.exports={main};
