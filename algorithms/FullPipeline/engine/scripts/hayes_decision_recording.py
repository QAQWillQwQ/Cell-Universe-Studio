"""Audit the unchanged common solver. This does not select or alter its outputs."""
from pathlib import Path
from functools import wraps
import gzip,json,hashlib,time

def install(output):
    import hayes_tracking.temporal_linkage as linkage
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    context=dict(stage='unknown',frame=None,seq=0)
    real_choose=linkage.choose;real_solver=linkage.solve_options
    @wraps(real_choose)
    def choose(*args,**kwargs):
        old=context['frame'];context['frame']=kwargs.get('frame',args[7] if len(args)>7 else None)
        try:return real_choose(*args,**kwargs)
        finally:context['frame']=old
    @wraps(real_solver)
    def solve(parents,children,options,*args,**kwargs):
        began=time.time();record=dict(stage=context['stage'],frame=context['frame'],parents=parents,
                                     children=children,options=options,started=began,solver_changed=False)
        try:
            chosen,report=real_solver(parents,children,options,*args,**kwargs)
            record.update(status='complete',chosen=chosen,solver=report)
            return chosen,report
        except BaseException as error:
            record.update(status='failed',error=str(error));raise
        finally:
            record['elapsed_seconds']=time.time()-began
            raw=json.dumps(record,separators=(',',':'),allow_nan=False).encode()
            name=f"{context['stage']}_{context['frame']}_{time.time_ns()}.json.gz"
            dest=output/name;dest.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
            if hashlib.sha256(gzip.decompress(dest.read_bytes())).digest()!=hashlib.sha256(raw).digest():
                raise IOError('Assignment audit readback mismatch')
    linkage.choose=choose;linkage.solve_options=solve
    return context
