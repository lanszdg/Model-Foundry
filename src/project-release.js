/* Resolve registry references once; serve and roll back exact, verified export snapshots. */
(function(root){'use strict';const C=root.FoundryCore,copy=x=>x==null?x:JSON.parse(JSON.stringify(x)),hash=x=>C.hash(JSON.stringify(x));
function need(value,message){if(!value)throw Error(message);}
function inspectArtifact(w,p,source){
 const run=p.runs.find(j=>j.id===source.exportRun),artifact=p.artifacts.find(a=>a.id===source.exportRun);
 need(run?.stage==='export'&&run.status==='COMPLETED'&&artifact?.stage==='export','注册来源必须是本工程完成的导出运行');
 need(artifact.path===source.artifact.path&&artifact.digest===source.artifact.digest,'导出资产记录已改变');
 need(typeof artifact.digest==='string','导出资产摘要缺失');const body=C.FileStore?.readJSON?C.FileStore.readJSON(w.state.files,artifact.path,artifact.digest):(()=>{const text=w.state.files[artifact.path];need(typeof text==='string'&&C.hash(text)===artifact.digest,'导出资产摘要不匹配');return JSON.parse(text);})();
 need(body.project===p.id&&body.model===p.model&&body.stage==='export'&&body.package?.binding,'导出资产的工程、模型或发布约定无效');
 const rows=body.releaseSnapshot?.rows||run.rows;need(Array.isArray(rows)&&rows.length&&hash(rows)===body.datasetDigest,'导出时的数据快照缺失或已改变');
 const j={model:body.model,stage:'deploy',recipe:copy(body.recipe),rows:copy(rows),datasetDigest:body.datasetDigest,sourceDigest:body.sourceDigest,trainingSourceDigest:body.trainingSourceDigest||body.sourceDigest,trainingModules:copy(body.trainingModules||null),trainingOptimization:copy(body.trainingOptimization||null),network:body.network||null,transformer:body.transformer||null,optimizer:body.optimizer||{},program:copy(body.program),budget:body.resourcePlan||null,executionPlan:body.executionPlan||null,executionContract:copy(body.releaseSnapshot?.executionContract||run.executionContract),environmentKey:body.environment?.key,environmentDigest:body.environment?.digest,environmentProfile:copy(body.environment?.profile||null),environmentFingerprint:body.environment?.fingerprint||null};
 need(j.network||j.transformer,'导出资产没有可执行权重');need(j.budget?.specDigest===body.capacitySpecDigest&&j.budget.ranks?.length===j.recipe.gpus,'导出资源合同缺失或不一致');
 need(JSON.stringify(C.ModelLab.binding(j))===JSON.stringify(body.package.binding),'导出权重、处理器、数据或评估合同已改变');
 need(JSON.stringify(C.ModelProtocol.inferenceSpec(j))===JSON.stringify(body.package.inferenceContract),'导出输入协议与处理器不一致');
 C.CosmosEnvironment?.assertFrozen(w,j);if(j.environmentKey){const e=w.state.engineering.environments[j.environmentKey];need(e&&hash(e.packages)===j.environmentDigest,'导出依赖环境已改变；先恢复对应版本环境');}
 return{body,job:j};
}
function resolve(w,p,uri,validateArtifact=true){
 need(typeof uri==='string'&&uri.length<1024,'填写 models:/名称/版本 或 models:/名称@别名');
 const match=uri.trim().match(/^models:\/([^/]+?)(?:@([^/@]+)|\/(\d+))$/);need(match,'仅接受明确版本或别名的 models:/ URI');
 let name,alias;try{name=decodeURIComponent(match[1]);alias=match[2]?decodeURIComponent(match[2]):null;}catch{throw Error('模型 URI 编码无效');}
 const route=alias?'registered-models/alias':'model-versions/get',query=new URLSearchParams({name,...(alias?{alias}:{version:match[3]})}),response=C.TrackingAPI.request(w,'GET','/api/2.0/mlflow/'+route+'?'+query);
 need(response.status===200,response.body?.message||'无法解析注册版本');const v=response.body.model_version;need(v?.status==='READY','注册版本尚未 READY');
 const s=C.TrackingAPI.store(w),source=v.source?.match(/^runs:\/([^/]+)\/checkpoint\.json$/);need(source&&source[1]===v.run_id,'此版本来源不是可验证的工程导出资产');
 const tracked=s.runs.find(r=>r.info.run_id===v.run_id);need(tracked?.origin?.project===p.id,'注册版本属于其他工程，不能混用数据和处理器');
 const artifact=p.artifacts.find(a=>a.id===tracked.origin.run);need(artifact,'注册版本的导出资产不存在');
 const value={schema:1,uri:uri.trim(),name:v.name,version:String(v.version),alias,source:v.source,trackingRun:v.run_id,project:p.id,exportRun:tracked.origin.run,artifact:copy(artifact),resolvedAt:w.state.clock};
 if(validateArtifact)inspectArtifact(w,p,value);value.digest=hash({...value,resolvedAt:undefined});return value;
}
function submit(w,p,source,rollbackOf=null){
 need(!p.runs.some(j=>['PENDING','RUNNING'].includes(j.status)),'先处理工程中的活动运行');need(w.state.services.storage&&w.state.mounts,'共享存储不可用');need(w.state.services.kubernetes,'启动服务前需要 Kubernetes');
 const {job:j}=inspectArtifact(w,p,source);C.SlurmPolicy?.admit(w,j.recipe.partition||'compute');
 Object.assign(j,{id:'run-'+(w.state.modelLab.nextRun+1),status:'PENDING',step:0,total:1,parent:source.exportRun,reference:copy(j.transformer),allocation:[],metrics:[],logs:['Resolved '+source.uri+' -> version '+source.version,'Pinned '+source.artifact.path+' / '+source.artifact.digest],rng:42,registrySource:copy(source),rollbackOf});
 w.state.modelLab.nextRun++;w.state.engineering.nextSchedulerId??=100000;j.schedulerId=++w.state.engineering.nextSchedulerId;C.ProjectTimeline?.create(j,w.state.clock);p.runs.unshift(j);return j;
}
function commit(w,p,j){
 const d=j.candidateDeployment;need(d,'缺少部署候选');const old=p.deployment;
 if(old){old.status=old.status==='READY'?'SUPERSEDED':old.status;old.allocation=[];old.hostReservation={};p.releaseHistory=(p.releaseHistory||[]).concat(old).slice(-12);}
 d.id=p.id+'/service-'+(p.nextService=(p.nextService||0)+1);d.created=w.state.clock;d.registrySource=copy(j.registrySource||null);d.exportArtifact=copy(j.registrySource?.artifact||p.artifacts.find(a=>a.id===j.parent)||null);d.rollbackOf=j.rollbackOf||null;
 p.deployment=d;delete j.candidateDeployment;return d;
}
const action=C.World.prototype.action;C.World.prototype.action=function(type,arg={}){if(!type.startsWith('project-release-'))return action.call(this,type,arg);try{const p=this.state.modelLab.projects.find(p=>p.id===(arg.project||this.state.modelLab.selected));need(p,'先选择模型工程');let result;
 if(type==='project-release-inspect'){p.releasePreview=resolve(this,p,arg.uri);result='已核对版本 '+p.releasePreview.version+' 与完整导出合同';}
 else if(type==='project-release-submit'){const source=resolve(this,p,arg.uri,false);if(arg.expected)need(p.releasePreview?.uri===source.uri&&arg.expected===source.digest,'检查后注册指向发生变化，请重新检查版本');const j=submit(this,p,source);result=j.id+' 已排队；候选就绪前当前服务继续运行';}
 else if(type==='project-release-rollback'){const old=p.releaseHistory?.find(d=>d.run===arg.run);need(old?.registrySource,'该历史服务没有可验证的注册来源');const j=submit(this,p,old.registrySource,old.run);result=j.id+' 已按历史资产重新验证，未重新解析别名';}
 else throw Error('Unknown release action');this.emit();return{ok:true,text:result};}catch(error){return{ok:false,text:error.message};}};
C.ProjectRelease={resolve,inspectArtifact,submit,commit};
})(globalThis);
