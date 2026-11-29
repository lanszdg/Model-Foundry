"""Independent Python packaging reference for the version semantics used by CUDA environments."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'.test-artifacts/v17-python'))
import packaging
from packaging.version import Version
from packaging.specifiers import SpecifierSet
versions=['0.9','1','1.0','1.0.1','1.0a1','1.0b2','1.0rc1','1.0.post1','1.0.dev1','1.0+cpu','1.0+cu128','1!1.0','2.10.0+cu128','2.10.0+cu130','2.13.0.dev20260731+cu130','4.57.6','5.24.1','2.2.6']
ranges=['','==1.0','!=1.0','>=1,<2','~=1.0','==1.*','>=1.0rc1,<2','==2.10.0','==2.10.0+cu128','>=4.57.1,<5.0.0','>=2.0.0,<2.3','>1.0','<=1.0','!=1.0.*']
result={'source':'https://packaging.pypa.io/en/stable/specifiers.html','packaging':packaging.__version__,'comparisons':[{'a':a,'b':b,'result':(Version(a)>Version(b))-(Version(a)<Version(b))}for a in versions for b in versions],'ranges':[{'version':v,'range':r,'result':SpecifierSet(r).contains(v)}for v in versions for r in ranges]}
(root/'docs/pep440-python-reference-v37.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print('Captured',len(result['comparisons']),'comparisons and',len(result['ranges']),'specifier results from packaging',packaging.__version__)
