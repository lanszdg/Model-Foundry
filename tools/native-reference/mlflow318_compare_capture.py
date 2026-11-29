"""Optional developer reference: run from repo root with mlflow==3.18.0.
Uses local SQLite and Flask HTTP handlers; the delivered HTML needs no Python.
Captures actual Compare run-id filters, quoted AND and NOT IN alongside baseline contracts.
"""
from pathlib import Path
import os,json,hashlib
root=Path('.test-artifacts/mlflow-v29/reference');root.mkdir(parents=True,exist_ok=True);uri='sqlite:///'+str((root/'native.db').resolve()).replace('\\','/')
os.environ['_MLFLOW_SERVER_FILE_STORE']=uri;os.environ['_MLFLOW_SERVER_REGISTRY_STORE']=uri;os.environ['MLFLOW_ENABLE_AI_GATEWAY']='false';os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
os.environ['_MLFLOW_SERVER_ARTIFACT_ROOT']=(root/'artifacts').resolve().as_uri()
import logging
logging.getLogger('mlflow.server.handlers').setLevel(logging.DEBUG)
import mlflow,sqlalchemy
from mlflow.server import app
from mlflow.server.graphql.graphql_schema_extensions import schema
assert mlflow.__version__=='3.18.0'
assert str(schema)==Path('docs/mlflow-schema-v27.graphql').read_text('utf8')
client=app.test_client();results=[]
def call(method,route,body=None,expected=200):
 r=client.open('/api/2.0/mlflow/'+route,method=method,json=body if method!='GET' else None,query_string=body if method=='GET' else None);data=r.get_json();results.append({'method':method,'route':route,'request':body,'status':r.status_code,'body':data});assert r.status_code==expected,(route,r.status_code,data);return data
import time
name='foundry-reference-'+str(time.time_ns())
e=call('POST','experiments/create',{'name':name});run=call('POST','runs/create',{'experiment_id':e['experiment_id'],'tags':[{'key':'mlflow.runName','value':'recorded-policy'}]})['run'];rid=run['info']['run_id']
call('POST','experiments/create',{'name':name},400);call('POST','runs/log-parameter',{'run_id':rid,'key':'lr','value':'0.001'});call('POST','runs/log-parameter',{'run_id':rid,'key':'lr','value':'0.01'},400)
call('POST','runs/log-metric',{'run_id':rid,'key':'loss','value':1.25,'step':1,'timestamp':1000});call('POST','runs/log-metric',{'run_id':rid,'key':'loss','value':.75,'step':2,'timestamp':2000});call('GET','metrics/get-history',{'run_id':rid,'metric_key':'loss'})
call('POST','registered-models/create',{'name':name});version=call('POST','model-versions/create',{'name':name,'source':'runs:/'+rid+'/checkpoint.json','run_id':rid})['model_version'];call('POST','registered-models/alias',{'name':name,'alias':'missing','version':'99'},404);call('POST','model-versions/update',{'name':name,'version':version['version'],'description':'wrong method'},405);call('POST','registered-models/alias',{'name':name,'alias':'candidate','version':version['version']});call('GET','registered-models/get',{'name':name});call('PATCH','model-versions/update',{'name':name,'version':version['version'],'description':'Recorded policy, pending deployment review'});call('GET','model-versions/get',{'name':name,'version':version['version']});call('POST','runs/update',{'run_id':rid,'status':'FINISHED'});call('GET','runs/get',{'run_id':rid})
call('POST','runs/set-tag',{'run_id':rid,'key':'note','value':'A AND B'})
call('POST','runs/search',{'experiment_ids':[e['experiment_id']],'filter':f"run_id IN ('{rid}','missing')"})
call('POST','runs/search',{'experiment_ids':[e['experiment_id']],'filter':f"attributes.run_id IN ('{rid}') AND tags.note = 'A AND B'"})
call('POST','runs/search',{'experiment_ids':[e['experiment_id']],'filter':f"attributes.run_id NOT IN ('missing')"})
methods={}
for rule in app.url_map.iter_rules():
 for prefix in ['/api/2.0/mlflow/','/api/3.0/mlflow/']:
  if rule.rule.startswith(prefix):methods.setdefault(rule.rule[len(prefix):],set()).update(rule.methods-{'HEAD','OPTIONS'})
Path('.test-artifacts/mlflow-v29/http-methods.json').write_text(json.dumps({key:sorted(value) for key,value in sorted(methods.items())},indent=2),encoding='utf8')
output={'version':mlflow.__version__,'sqlalchemy':sqlalchemy.__version__,'schemaSha256':hashlib.sha256(str(schema).encode()).hexdigest(),'cases':results};Path('.test-artifacts/mlflow-v29/reference.json').write_text(json.dumps(output,indent=2),encoding='utf8');print('Reference captured',len(results),'native REST exchanges')

