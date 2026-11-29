"""Rebuild the offline PEP 440 bundle from its pinned, checksum-verified npm tarball."""
import argparse,base64,hashlib,json,subprocess,tarfile,tempfile,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--esbuild',required=True,help='Path to pinned esbuild 0.28.2 executable');args=p.parse_args()
root=Path(__file__).resolve().parents[2];compiler=Path(args.esbuild).resolve()
assert subprocess.check_output([str(compiler),'--version'],text=True).strip()=='0.28.2'
source=json.loads((root/'third-party/pep440/SOURCE.json').read_text('utf8'))
raw=urllib.request.urlopen(source['url'],timeout=60).read();assert 'sha512-'+base64.b64encode(hashlib.sha512(raw).digest()).decode()==source['integrity']
with tempfile.TemporaryDirectory(prefix='foundry-pep440-')as temp:
 d=Path(temp);archive=d/'package.tgz';archive.write_bytes(raw)
 with tarfile.open(archive)as tar:
  for m in tar.getmembers():
   if not m.isfile():continue
   rel=Path(m.name);assert rel.parts[0]=='package' and '..'not in rel.parts
   dest=d/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(tar.extractfile(m).read())
 (d/'entry.mjs').write_text("import * as PEP440 from './package/index.js';\nglobalThis.FoundryPEP440=PEP440;\n",encoding='utf8')
 output=root/'src/vendor/pep440.js'
 subprocess.run([str(compiler),str(d/'entry.mjs'),'--bundle','--format=iife','--platform=browser','--target=es2022','--minify','--legal-comments=inline','--outfile='+str(output)],check=True)
 assert hashlib.sha256(output.read_bytes()).hexdigest()==source['bundleSha256'],'Pinned bundle differs'
print('Verified and rebuilt @renovatebot/pep440 6.0.1')
