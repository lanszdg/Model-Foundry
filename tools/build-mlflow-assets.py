"""Verify an official wheel and rebuild its unchanged, offline frontend asset bundle."""
from pathlib import Path
import argparse,base64,gzip,hashlib,json,zipfile
parser=argparse.ArgumentParser();parser.add_argument('--wheel',required=True);parser.add_argument('--manifest',default='docs/mlflow-ui-assets-v27.json');parser.add_argument('--output',default='src/vendor/mlflow-ui-assets.js');args=parser.parse_args()
manifest=json.loads(Path(args.manifest).read_text('utf8'));wheel=Path(args.wheel);assert hashlib.sha256(wheel.read_bytes()).hexdigest()==manifest['wheel']['sha256'],'Wheel SHA256 mismatch';files={};prefix='mlflow/server/js/build/'
with zipfile.ZipFile(wheel) as archive:
 for item in manifest['files']:
  name=item['path'];assert not name.startswith('/') and '..' not in Path(name).parts,'Invalid asset path';raw=archive.read(prefix+name);assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'],'Asset mismatch: '+name;files[name]={'data':base64.b64encode(gzip.compress(raw,mtime=0)).decode(),'sha256':item['sha256'],'bytes':len(raw)}
payload={'version':manifest['version'],'source':'https://github.com/mlflow/mlflow/tree/v'+manifest['version']+'/mlflow/server/js','files':files};target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text('/* MLflow '+manifest['version']+' unmodified wheel distribution assets. Apache-2.0; bundled license files retained. */\nglobalThis.FoundryMLflowAssets='+json.dumps(payload,separators=(',',':'))+';\n','utf8');print('Verified and packed',len(files),'official assets')
