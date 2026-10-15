"""Run pinned production G2 on a raw-only manifest; no annotation inputs."""
from pathlib import Path
import sys,subprocess,os,json,hashlib,time,threading,argparse
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Cell_Genesis_Studio/src'))
from celluniverse_napari_app.portable_config import read_document,portable_binary,materialize_config
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-manifest',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--config',type=Path,default=ROOT/'C++/config/Yaml_Cell_Illuminate/Cell_illuminate_G2GeometrySelectionRelation_20261004.1522.yaml')
parser.add_argument('--workers',type=int,default=2)
args=parser.parse_args()
config=args.config.resolve();binary=portable_binary(read_document(config));out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
manifest=json.loads(args.raw_manifest.read_text());assert all(set(r)=={'key','pos','frame','variant','raw'} for r in manifest)
lock=threading.Lock();results=[]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(config)=='7f99b2b9ed19bb5c9f013bfef84a8849e67af3d75fa5cf988183fea86be1e1e7'
assert sha(binary)=='82d8c28684b0331fdfc4e12bb092e4b92d957348b1093f3cc23341b7b27f241c'
def run(row):
 raw=Path(row['raw']);target=out/'predictions'/f"{row['key']}_{row['variant']}";target.mkdir(parents=True,exist_ok=False)
 resolved=materialize_config(config,target);pred=target/'prediction.csv';cmd=[str(binary),'--cell-lumen',str(raw),str(target),str(resolved),str(pred)]
 record=dict(row,raw_sha256=sha(raw),binary=str(binary),binary_sha256=sha(binary),source_config=str(config),source_config_sha256=sha(config),resolved_config=str(resolved),resolved_config_sha256=sha(resolved),command=cmd,gt_read=False,cache_reused=False,run_script_sha256=sha(__file__))
 start=time.time()
 with (target/'console.log').open('w') as log:
  execution=subprocess.run(cmd,cwd=target,env=dict(os.environ,CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF='1'),stdout=log,stderr=subprocess.STDOUT,timeout=600)
 record.update(returncode=execution.returncode,seconds=time.time()-start,prediction_csv=str(pred),prediction_sha256=sha(pred) if pred.exists() else None)
 (target/'run_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
 with lock:
  results.append(record);(out/'prediction_index.partial.json').write_text(json.dumps(sorted(results,key=lambda r:(r['key'],r['variant'])),indent=2)+'\n')
 print(row['key'],row['variant'],execution.returncode,round(record['seconds'],2),flush=True)
 return record
with ThreadPoolExecutor(max_workers=args.workers) as pool:complete=list(pool.map(run,manifest))
(out/'prediction_index.json').write_text(json.dumps(complete,indent=2)+'\n')
print('complete',len(complete),flush=True)
