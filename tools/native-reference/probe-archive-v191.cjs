/* Inspect an exported project without converting its entire state to JSON. */
const fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert/strict');
const C=require('../../src/engine');require('../../src/systems');require('../../src/runtime');require('../../src/archive');
async function main(){
 const input=process.argv[2];if(!input)throw Error('Usage: node --max-old-space-size=8192 tools/native-reference/probe-archive-v191.cjs <export.foundry.gz>');
 const started=Date.now(),bytes=fs.readFileSync(input),decoded=await FoundryArchive.decode(bytes),before=decoded.state;
 if(!before)throw Error('Project state is missing');
 const digest=s=>crypto.createHash('sha256').update(s).digest('hex'),files=new Map(Object.entries(before.files).map(([p,s])=>[p,digest(s)]));
 const world=new C.World(before);for(const [p,hash]of files)assert.equal(digest(world.state.files[p]),hash,'restored file '+p);
 let arrays=0;for(let i=0;i<(before.modelLab?.projects.length||0);i++){
  const prior=before.modelLab.projects[i],next=world.state.modelLab.projects[i];
  assert.deepEqual(next.deployment?.robotState,prior.deployment?.robotState);
  for(let j=0;j<prior.runs.length;j++)if(prior.runs[j].network){
   const a=prior.runs[j].network.parameters,b=next.runs[j].network.parameters;
   assert.notEqual(a,b);assert.equal(digest(Buffer.from(Float64Array.from(a).buffer)),digest(Buffer.from(Float64Array.from(b).buffer)));arrays++;
  }
 }
 console.log(JSON.stringify({passed:true,input:path.basename(input),compressedBytes:bytes.length,verifiedFiles:files.size,verifiedRunParameterArrays:arrays,ms:Date.now()-started,heapUsed:process.memoryUsage().heapUsed}));
}
if(require.main===module)main().catch(e=>{console.error(e.stack);process.exitCode=1;});
