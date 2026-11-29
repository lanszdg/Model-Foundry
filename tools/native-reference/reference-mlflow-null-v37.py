"""Capture the experiment-tag filters actually requested by the upstream 3.18 frontend."""
from pathlib import Path
import json,os
root=Path(__file__).resolve().parents[2];folder=root/'.test-artifacts/mlflow-v37';folder.mkdir(exist_ok=True)
uri='sqlite:///'+(folder/'null-filter.db').as_posix()
os.environ.update({'_MLFLOW_SERVER_FILE_STORE':uri,'_MLFLOW_SERVER_REGISTRY_STORE':uri,'MLFLOW_ENABLE_AI_GATEWAY':'false','MLFLOW_DISABLE_AGENT_HINT':'1','_MLFLOW_SERVER_ARTIFACT_ROOT':(folder/'artifacts').as_uri()})
import mlflow
from mlflow.server import app
assert mlflow.__version__=='3.18.0'
client=app.test_client()
def call(route,body):
 r=client.post('/api/2.0/mlflow/'+route,json=body);return {'route':route,'request':body,'status':r.status_code,'body':r.get_json()}
import time
prefix='Foundry-v37-'+str(time.time_ns());first=call('experiments/create',{'name':prefix+'-empty'})['body']['experiment_id'];second=call('experiments/create',{'name':prefix+'-tagged','tags':[{'key':'mlflow.experiment.isGateway','value':'true'}]})['body']['experiment_id']
cases=[]
for f in ['tags.`mlflow.experiment.isGateway` IS NULL','tags.`mlflow.experiment.isGateway` IS NOT NULL','tags.`mlflow.experiment.isGateway` = \'true\'','name LIKE \'%empty\' AND tags.`mlflow.experiment.isGateway` IS NULL','tags.`mlflow.experiment.isGateway` IS MISSING']:
 cases.append(call('experiments/search',{'filter':"name LIKE '"+prefix+"%' AND "+f,'order_by':['name ASC'],'max_results':100}))
result={'version':mlflow.__version__,'source':'https://github.com/mlflow/mlflow/tree/v3.18.0','experiments':{'empty':first,'tagged':second},'prefix':prefix,'cases':cases}
(root/'docs/mlflow-null-filter-reference-v37.json').write_text(json.dumps(result,indent=2),encoding='utf8');print([(c['status'],len(c['body'].get('experiments',[])))for c in cases])
