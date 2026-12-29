/* Scene construction and physical control precede dataset collection. */
(function(root){'use strict';const C=root.FoundryCore,R=C.RobotWorld,prior=C.World.prototype.action;
function project(world,arg){const p=world.state.modelLab?.projects.find(p=>p.id===(arg.project||world.state.modelLab.selected));world.need(p&&R.supported(p.model),'选择 GR00T 或 VLA-JEPA 工程');world.need(C.NativeMuJoCo.ready,'原生物理内核尚未就绪');return p;}
function frame(preview){preview.frame=R.camera(preview.state,preview.camera||'front',64);return preview;}
C.World.prototype.action=function(type,arg={}){if(!type.startsWith('model-lab-scene-'))return prior.call(this,type,arg);try{const p=project(this,arg),path=C.ModelLab.base(p)+'/environment.xml',xml=this.state.files[path]||R.scene,digest=C.hash(xml);let preview=p.scenePreview;
 if(type==='model-lab-scene-load'){const inspection=R.describe(xml),state=R.environment(42,{xml});try{const next=frame({state,inspection,sourceDigest:digest,action:[0,0,0,0,0,0,1],camera:preview?.camera||'front'});if(preview?.state)R.dispose(preview.state);p.scenePreview=next;}catch(error){R.dispose(state);throw error;}}
 else{this.need(preview?.state,'先加载场景');this.need(preview.sourceDigest===digest,'场景 XML 已修改，请重新加载后再操作');if(type==='model-lab-scene-controls'){this.need(Array.isArray(arg.values)&&arg.values.length===7&&arg.values.every((v,i)=>Number.isFinite(v)&&v>=(i===6?0:-1)&&v<=1),'需要七维有效控制值');preview.action=[...arg.values];}
  else if(type==='model-lab-scene-camera'){this.need(['front','wrist'].includes(arg.view),'相机视角无效');preview.camera=arg.view;frame(preview);}
  else if(type==='model-lab-scene-step'){let action=[...preview.action];if(arg.axis!==undefined){this.need(Number.isInteger(arg.axis)&&arg.axis>=0&&arg.axis<6&&[-1,1].includes(arg.direction),'点动轴无效');action=[0,0,0,0,0,0,preview.action[6]];action[arg.axis]=arg.direction;}if(arg.gripper!==undefined){this.need([0,1].includes(arg.gripper),'夹爪控制无效');action=[0,0,0,0,0,0,arg.gripper];preview.action[6]=arg.gripper;}R.step(preview.state,action);if(arg.redraw!==false)frame(preview);}
  else throw Error('Unknown scene operation');}
 this.emit();return{ok:true,text:type==='model-lab-scene-load'?'场景已编译，读取实际关节、执行器与传感器接口':'场景控制已执行'};
 }catch(error){return{ok:false,text:error.message};}};
C.RobotScene={frame};
})(globalThis);
