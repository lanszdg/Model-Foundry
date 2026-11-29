/* Shared engineering clock and evidence context; no changes to upstream UI assets. */
(function(root){'use strict';const C=root.FoundryCore;
const terminal=s=>['COMPLETED','CANCELLED','FAILED'].includes(s);
function transition(j,status,clock){const t=j.timeline??={schema:1,historyIncomplete:true,events:[]};if(t.events.at(-1)?.status===status)return;t.events.push({status,clock});if(status==='RUNNING')t.started??=clock;if(terminal(status))t.ended=clock;else delete t.ended;}
function create(j,clock){j.timeline={schema:1,submitted:clock,events:[]};transition(j,'PENDING',clock);}
function resolve(w,hash,tab=''){const s=C.TrackingAPI.synchronize(w,C.TrackingAPI.store(w));let url;try{url=new URL(String(hash).replace(/^#/,''),'http://mlflow:5000');}catch{return null;}let parts;try{parts=url.pathname.split('/').filter(Boolean).map(decodeURIComponent);}catch{return null;}let project=null,run=null,trackingRun=null,kind='overview',version=null;const bind=r=>{const p=w.state.modelLab.projects.find(p=>p.id===r?.origin?.project),j=p?.runs.find(j=>j.id===r?.origin?.run);if(p&&j){project=p.id;run=j.id;trackingRun=r.info.run_id;}};
 if(parts[0]==='experiments'){project=s.experiments.find(e=>e.experiment_id===parts[1])?.foundryProject||null;kind='experiment';if(parts[2]==='runs'&&parts[3]){const r=s.runs.find(r=>r.info.run_id===parts[3]&&r.info.experiment_id===parts[1]);project=null;bind(r);kind='run';}if(parts.some(x=>x.includes('compare')))kind='comparison';}
 if(parts[0]==='models'){kind='registry';const name=parts[1];if(parts[2]==='versions'&&parts[3]){version=parts[3];bind(s.runs.find(r=>r.info.run_id===s.modelVersions.find(v=>v.name===name&&v.version===version)?.run_id));kind='version';}}
 const topic=kind==='version'?'serving':/artifact/i.test(tab)?'reproducibility':kind==='run'||kind==='comparison'?'evaluation':'route';return{software:'mlflow',hash:String(hash),tab:String(tab).slice(0,120),kind,project,run,trackingRun,version,topic};}
function apply(w,hash,tab){const value=resolve(w,hash,tab);if(!value)return null;if(JSON.stringify(w.state.operationContext)===JSON.stringify(value))return value;w.state.operationContext=value;if(value.project)w.state.modelLab.selected=value.project;w.emit();return value;}
function observed(w,p){const c=w.state.operationContext;if(c?.software!=='mlflow'||c.project!==p.id||!c.run)return null;return p.runs.find(j=>j.id===c.run)||null;}
C.ProjectTimeline={create,transition};C.OperationContext={resolve,apply,observed};
})(globalThis);
