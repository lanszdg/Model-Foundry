/* Rebuild the bundled TOML parser and standalone validator from pinned npm packages. */
const fs=require('fs'),vm=require('vm'),path=require('path'),root=path.resolve(__dirname,'../..'),base=path.resolve(process.env.MF_CONFIG_VENDOR_ROOT||path.join(root,'.test-artifacts/v44-node/node_modules'));
const Ajv=require(base+'/ajv/dist/2020').default,standalone=require(base+'/ajv/dist/standalone').default,cache=path.join(root,'.test-artifacts');
globalThis.FoundryCore={};vm.runInThisContext(fs.readFileSync(path.join(root,'src/cosmos-config-assets.js'),'utf8'));const schema=FoundryCore.CosmosConfigAssets.schema;
for(const[name,version]of[['@ltd/j-toml','1.38.0'],['ajv','8.20.0']])if(require(base+'/'+name+'/package.json').version!==version)throw Error('Expected '+name+'@'+version);
const ajv=new Ajv({strict:false,allErrors:true,code:{source:true}});fs.mkdirSync(cache,{recursive:true});const validator=path.join(cache,'cosmos-schema-validator-v44.cjs'),entry=path.join(cache,'config-v44-entry.js');
fs.writeFileSync(validator,standalone(ajv,ajv.compile(schema)));fs.writeFileSync(entry,`import * as TOML from ${JSON.stringify((base+'/@ltd/j-toml/index.mjs').replaceAll('\\','/'))};import validate from './cosmos-schema-validator-v44.cjs';export {TOML,validate};`);
require(base+'/esbuild').buildSync({entryPoints:[entry],bundle:true,format:'iife',globalName:'FoundryNativeTOML',target:'es2022',minify:true,legalComments:'inline',outfile:path.join(root,'src/vendor/native-toml.js')});
console.log('Rebuilt native-toml.js; run node build.mjs to embed it into HTML.');
