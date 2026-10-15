"""Runtime-local IO with no experiment-directory or GT dependencies."""
from pathlib import Path
import builtins,csv,hashlib,io,json,os
HERE=Path(__file__).resolve().parent
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(path)
def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def guard(allowed,out):
    allowed={str(Path(p).resolve()) for p in allowed};out=Path(out).resolve();opened=[];denied=[]
    def check(p,mode='r'):
        if not isinstance(p,(str,bytes,os.PathLike)) or ('r' not in str(mode) and '+' not in str(mode)):return
        path=Path(os.fsdecode(p)).resolve();name=str(path);low=name.lower()
        forbidden=any(x in low for x in ('/human/','/human_pos5/',"dr.pavac's datasets",'trusted_gt','/supervision_','action_labels','/targets/','evaluation.json'))
        system=any(name.startswith(x) for x in ('/System/','/Library/Frameworks/Python.framework/','/usr/','/private/var/db/'))
        if forbidden or not (name in allowed or path.is_relative_to(out) or system):
            denied.append(name);raise PermissionError('NATIVE_RUNTIME_READ_DENIED: '+name)
        opened.append(name)
    old,oldio,oldos=builtins.open,io.open,os.open
    def op(p,mode='r',*a,**k):check(p,mode);return old(p,mode,*a,**k)
    def oi(p,mode='r',*a,**k):check(p,mode);return oldio(p,mode,*a,**k)
    def oo(p,flags,*a,**k):
        if flags&os.O_RDWR or not flags&os.O_WRONLY:check(p,'r')
        return oldos(p,flags,*a,**k)
    builtins.open,io.open,os.open=op,oi,oo
    probes=[]
    for p in [HERE/'Human/probe.csv',HERE/'supervision_train_v3/targets.csv',HERE/'evaluation.json']:
        try:p.open();raise AssertionError('Guard failed')
        except PermissionError:probes.append(str(p))
    denied.clear();return opened,denied,probes
