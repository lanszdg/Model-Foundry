from pathlib import Path
import os,json
root=Path('.test-artifacts/mlflow-artifacts-v33');target=root/'data/1/run-http/artifacts/nested/中文.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes('A中B'.encode())
os.environ['_MLFLOW_SERVER_ARTIFACT_DESTINATION']=str((root/'data').resolve());os.environ['_MLFLOW_SERVER_SERVE_ARTIFACTS']='true';os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
import mlflow
from mlflow.server import app,ARTIFACTS_DESTINATION_ENV_VAR,SERVE_ARTIFACTS_ENV_VAR
os.environ[ARTIFACTS_DESTINATION_ENV_VAR]=str((root/'data').resolve());os.environ[SERVE_ARTIFACTS_ENV_VAR]='true'
assert mlflow.__version__=='3.18.0'
client=app.test_client();url='/api/2.0/mlflow-artifacts/artifacts/1/run-http/artifacts/nested/中文.json';cases=[]
for method,headers in [('GET',{}),('GET',{'Range':'bytes=2-3'}),('GET',{'Range':'bytes=-2'}),('GET',{'Range':'bytes=3-'}),('GET',{'Range':'bytes=0-999'}),('GET',{'Range':'bytes=8-9'}),('HEAD',{}),('POST',{})]:
 r=client.open(url,method=method,headers=headers);cases.append({'method':method,'headers':headers,'status':r.status_code,'responseHeaders':{k:v for k,v in r.headers.items() if k.lower() in ['content-type','content-length','content-range','accept-ranges','allow']},'bytes':list(r.data) if r.status_code<300 else None})
assert cases[0]['bytes']==list('A中B'.encode()),cases
out={'version':mlflow.__version__,'scope':'unmodified installed MLflow Flask artifact handler with local repository, Unicode file, Range and HEAD','cases':cases};Path('docs/mlflow-artifact-reference-v33.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(out,ensure_ascii=True,indent=2))
