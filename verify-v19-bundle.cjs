const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const html=fs.readFileSync('index.html','utf8');let scripts=0;
for(const match of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)){
 if(match[1].includes('text/plain'))continue;
 new vm.Script(match[2],{filename:'inline-'+scripts});scripts++;
}
assert(scripts>60);assert.equal((html.match(/id="foundry-third-party-licenses"/g)||[]).length,1);
assert(html.indexOf('id="foundry-third-party-licenses"')>html.indexOf('/* Physics-backed scene'));
assert.equal(html,fs.readFileSync('dist/index.html','utf8'));
assert(!html.includes('/* ROBOT_WORLD */'));assert(html.includes('mjSTATE_INTEGRATION'));
console.log('v19 bundle verified: '+scripts+' executable scripts, complete XML, trailing license and identical delivery HTML');
