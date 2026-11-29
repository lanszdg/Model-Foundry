const assert=require('assert/strict'),C=require('./src/engine'),saved=new C.World().state;
saved.largeProjectMarker={parameters:Array.from({length:4096},(_,i)=>i/7),files:{model:'checkpoint'}};
const original=JSON.stringify;let world;
try{JSON.stringify=function(value,...args){assert(value!==saved,'world restoration must not serialize the entire archive into one string');return original(value,...args);};world=new C.World(saved);}finally{JSON.stringify=original;}
assert.deepEqual(world.state.largeProjectMarker,saved.largeProjectMarker);
world.state.largeProjectMarker.parameters[0]=999;
assert.equal(saved.largeProjectMarker.parameters[0],0,'restored world owns separate mutable parameter arrays');
console.log('PASS: world restore avoids monolithic JSON and preserves independent state');
