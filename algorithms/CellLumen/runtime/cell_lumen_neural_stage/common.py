"""Shared target-free IO. Importing this module reads no experiment data."""
from pathlib import Path
import builtins,csv,gzip,hashlib,io,json,os
import numpy as np

HERE=Path(__file__).resolve().parent
CONTROL=HERE
LEARN=CONTROL/'candidate_learning'
ROOT=CONTROL.parent

def check_stop():
    if (HERE/'STOP_REQUESTED').exists():raise RuntimeError('Cooperative stop requested; completed artifacts preserved')

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read_csv(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,fields,rows):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)

def install_gt_guard():
    """Deny annotation/supervision reads, including this branch's new targets."""
    blocked=[];reads=[]
    denied={str((LEARN/'manifest.json').resolve()),str((ROOT/'neural_full_frame_v1/manifest.json').resolve())}
    def check(file,mode='r'):
        if not isinstance(file,(str,bytes,os.PathLike)):return
        if 'r' not in str(mode) and '+' not in str(mode):return
        p=str(Path(os.fsdecode(file)).resolve());name=Path(p).name
        bad=(p in denied or '/Human/' in p or '/Human_pos5/' in p or 'trusted_gt_manifest' in p
             or '/supervision_train_v3/' in p or '/residual_recall/targets/' in p
             or '/control_supervision/' in p or '/absolute_recall_audit/' in p
             or name.startswith('evaluation') or 'diagnosis' in name or name.startswith('weak_bags')
             or name.startswith('supervision') or name.startswith('targets')
             or (str(LEARN) in p and name=='edges.csv')
             or ('residual_recall' in p and name in ('target_manifest.json','target_audit.json')))
        if bad:blocked.append(p);raise RuntimeError('GT_READ_DENIED: '+p)
        reads.append(p)
    old_open=builtins.open;old_io=io.open;old_os=os.open
    def safe_open(file,mode='r',*a,**k):check(file,mode);return old_open(file,mode,*a,**k)
    def safe_io(file,mode='r',*a,**k):check(file,mode);return old_io(file,mode,*a,**k)
    def safe_os(file,flags,*a,**k):
        if flags & os.O_RDWR or not flags & os.O_WRONLY:check(file,'r')
        return old_os(file,flags,*a,**k)
    builtins.open=safe_open;io.open=safe_io;os.open=safe_os
    return blocked,reads

def physical_points(points):
    return np.asarray(points,dtype=np.float64)*np.array([1.,1.,4.])

def raw_points(points):
    return np.asarray(points,dtype=np.float64)/np.array([1.,1.,4.])

def load_inputs(entry):
    assert all(n.startswith('f_') and not any(v in n.lower() for v in ('gt','target','annotation')) for n in entry['node_feature_names']+entry['edge_feature_names'])
    assert sha(entry['node_csv'])==entry['node_sha256']
    assert sha(entry['edge_csv'])==entry['edge_sha256']
    nodes=read_csv(entry['node_csv']);edges=read_csv(entry['edge_csv'])
    result=dict(node_features=np.array([[float(r[k]) for k in entry['node_feature_names']] for r in nodes],np.float32),
        edge_features=np.array([[float(r[k]) for k in entry['edge_feature_names']] for r in edges],np.float32),
        frame_features=np.array(entry['frame_features'],np.float32),
        edge_endpoints=np.array([[int(r['left']),int(r['right'])] for r in edges],np.int64),
        candidate_ids=np.array([int(r['candidate_id']) for r in nodes],np.int64),
        points=np.array([[float(r[k]) for k in ('x','y','z')] for r in nodes],np.float64),
        is_original=np.array([int(r['is_original']) for r in nodes],np.int64),
        original_row_1based=np.array([int(r['original_row_1based']) for r in nodes],np.int64))
    forbidden={'foreground_target','instance_index','ignore_reason','same_instance_target','target','gt_count'}
    assert not forbidden.intersection(result)
    for k in ('node_features','edge_features','frame_features'):
        assert np.isfinite(result[k]).all(),(entry['key'],k)
    assert result['edge_endpoints'].min()>=0
    assert result['edge_endpoints'].max()<len(result['node_features'])
    return result

def normalize(d,normalizer):
    out=dict(d)
    for k,s in normalizer['statistics'].items():
        out[k]=((d[k]-np.asarray(s['mean'],dtype=np.float32))/np.asarray(s['scale'],dtype=np.float32)).astype(np.float32)
    return out
