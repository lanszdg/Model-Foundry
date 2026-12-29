/* Python packaging 26.2 singleton membership: prerelease fallback and zero-padded prefix matching. */
(function(root){'use strict';const P=root.FoundryPEP440;
function satisfies(version,range){if(!P.valid(version)||!P.validRange(range))return false;const parts=String(range).split(',').map(v=>v.trim()).filter(Boolean),rest=[],v=P.explain(version);for(const part of parts){const m=/^(==|!=)\s*(?:(\d+)!)?(\d+(?:\.\d+)*)\.\*$/.exec(part);if(!m){rest.push(part);continue;}const release=m[3].split('.').map(Number),same=v.epoch===Number(m[2]||0)&&release.every((n,i)=>n===(v.release[i]||0));if((m[1]==='=='&&!same)||(m[1]==='!='&&same))return false;}return P.filter([version],rest.join(',')).length===1;}
root.FoundryPythonVersions={...P,satisfies};
})(globalThis);
