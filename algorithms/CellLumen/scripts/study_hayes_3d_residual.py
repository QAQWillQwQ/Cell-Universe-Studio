#!/usr/bin/env python3
"""Oracle stress test of image objectives, not a detector or a tracking benchmark.

GT constructs deliberately perturbed competing shapes. The image objective alone
chooses a candidate; GT is then used to measure the choice. Stable G2 is never
modified or called with GT. Every objective uses the same fixed voxel domain.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, time
import numpy as np
import tifffile
from scipy.spatial.transform import Rotation
from skimage.filters import threshold_otsu

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'C++/tmp/hayes3d_20261005/residual'
DATA = Path('/Volumes/T9/🦠Cell Universe/💿Data')
GT = ROOT/"C++/config/Dr.Pavac's Datasets"
METHODS = ['signed_max', 'absolute_max', 'squared_max', 'binary_otsu', 'fitted_levels', 'fitted_gaussian']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20), b''):h.update(b)
    return h.hexdigest()

def geometry(r):
    """Preserve the saved review ellipsoid in raw TIFF coordinates."""
    scale=float(r.get('voxel_size_z') or 0)/((float(r.get('voxel_size_x') or 0)+float(r.get('voxel_size_y') or 0))/2 or 1)
    if scale<=0:scale=float(r['cRadius'])/float(r['displayCRadius'])
    z=float(r['displayZ']) if r.get('displayZ') else float(r['z'])/scale
    c=float(r['displayCRadius'])*scale if r.get('displayCRadius') else float(r['cRadius'])
    radii=np.array([float(r['aRadius']),float(r['bRadius']),c])
    R=Rotation.from_euler('xyz',[float(r.get(k) or 0) for k in ['theta_x','theta_y','theta_z']]).as_matrix()
    invS=np.diag([1,1,1/scale]); tensor=invS@R@np.diag(radii*radii)@R.T@invS
    return np.array([float(r['x']),float(r['y']),z]),tensor

def input_manifest():
    m=json.loads((OUT.parent/'lineage/gt_manifest.json').read_text())
    cases=[]
    for f in m['raw_frames']:
        rs=[r for r in m['rows'] if r['frame']==f['frame']]
        cases.append(dict(case=f"pos1_f{f['frame']:03}",raw=f['path'],raw_sha256=f['sha256'],gt=m['source_csv'],gt_sha256=m['source_sha256'],cells=[dict(name=r['node_id'],center=r['raw_xyz'],tensor=r['raw_shape_tensor'],unknown=r['explicit_unknown']) for r in rs]))
    specs=[(6,5,'5_5cells*'),(6,25,'25_14cells*'),(6,45,'45_25cells*'),(1,72,'72_57cells*'),(8,100,'100*88cells*')]
    for pos,frame,pattern in specs:
        folder=GT/f'Pos{pos}'/('Human_Anotation_pos6' if pos==6 else 'Human_Annotation')
        paths=list(folder.glob(pattern));assert len(paths)==1,paths
        p=paths[0];rs=list(csv.DictReader(p.open()));cells=[]
        for r in rs:
            c,t=geometry(r);cells.append(dict(name=r['name'],center=c.tolist(),tensor=t.tolist(),unknown='unknown' in r.get('objectCategory','').lower()))
        raw=DATA/f'PAVAK_2026/Pos{pos}/SPIMA/SPIMA_t{frame:03}.tif'
        cases.append(dict(case=f'pos{pos}_f{frame:03}',raw=str(raw),raw_sha256=sha(raw),gt=str(p),gt_sha256=sha(p),cells=cells))
    return cases

def hypotheses(center,tensor,zscale=4.):
    S=np.diag([1.,1.,zscale]);T=S@tensor@S
    eig,R=np.linalg.eigh(T);rr=np.sqrt(eig);order=np.argsort(rr)[::-1];rr,R=rr[order],R[:,order]
    eq=float(np.prod(rr)**(1/3));invS=np.diag([1.,1.,1/zscale])
    H=[]
    shifts=[np.zeros(3)] + [np.eye(3)[ax]*d*eq for ax in range(3) for d in [-.6,-.3,.3,.6]]
    # Reference first, and transformations all fixed before seeing results.
    for shift in shifts:
        for size in [1.,.5,.65,.8,1.2,1.5]:
            H.append(dict(center=center+invS@shift,tensor=tensor*size**2,kind='shift_scale',scale=size,shift=float(np.linalg.norm(shift))))
    for ax in range(3):
        for factor in [.7,1.3]:
            radii=rr.copy();radii[ax]*=factor
            H.append(dict(center=center,tensor=invS@R@np.diag(radii*radii)@R.T@invS,kind='axis',scale=factor,shift=0.))
        for angle in [-np.pi/12,np.pi/12]:
            Q=Rotation.from_rotvec(np.eye(3)[ax]*angle).as_matrix()
            H.append(dict(center=center,tensor=invS@Q@T@Q.T@invS,kind='rotation',scale=1.,shift=0.))
    return H,eq

def domain(volume,H,other_cells,index,max_samples):
    lo=np.floor(np.min([h['center']-1.05*np.sqrt(np.diag(h['tensor'])) for h in H],axis=0))-2
    hi=np.ceil(np.max([h['center']+1.05*np.sqrt(np.diag(h['tensor'])) for h in H],axis=0))+3
    lo=np.maximum(lo,0).astype(int);hi=np.minimum(hi,np.array(volume.shape[::-1])).astype(int)
    zz,yy,xx=np.mgrid[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]
    xyz=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()]).astype(float)
    values=volume[zz,yy,xx].ravel().astype(float)
    # Oracle ownership exclusion is fixed for ALL hypotheses. Report explicitly.
    # A separate unrestricted-domain sensitivity run can be selected by flag.
    if other_cells is not None:
        valid=np.ones(len(xyz),bool)
        for j,c in enumerate(other_cells):
            if j==index:continue
            d=xyz-np.array(c['center']);T=np.array(c['tensor'])
            extent=np.sqrt(np.diag(T))
            if np.any(np.array(c['center'])+extent<lo) or np.any(np.array(c['center'])-extent>hi):continue
            valid &= np.einsum('ni,ij,nj->n',d,np.linalg.inv(T),d)>1
        xyz,values=xyz[valid],values[valid]
    n=len(values)
    # Deterministic stratified linear indices, same sample for all hypotheses.
    ids=np.linspace(0,n-1,min(n,max_samples),dtype=int)
    return xyz,values,ids

def cost_bank(xyz,values,H):
    b=float(np.median(values));B=max(float(values.max()-b),1e-6)
    y=(values-b)/B
    try:thr=float(threshold_otsu(values))
    except ValueError:thr=float(values[0])
    binary=values>thr
    costs=np.empty((len(H),len(METHODS)))
    for i,h in enumerate(H):
        d=xyz-h['center'];rho=np.einsum('ni,ij,nj->n',d,np.linalg.inv(h['tensor']),d)
        mask=rho<=1
        residual=mask.astype(float)-y
        costs[i,0]=float(residual.mean())
        costs[i,1]=float(np.abs(residual).mean())
        costs[i,2]=float(np.mean(residual*residual))
        costs[i,3]=float(np.mean(mask!=binary))
        # Profile out local background and foreground amplitude (foreground >= bg).
        for col,g in [(4,mask.astype(float)),(5,np.exp(-.5*rho))]:
            gc=g-g.mean();yc=y-y.mean();den=float(gc@gc)
            amp=max(0.,float(gc@yc)/den) if den>1e-12 else 0.
            r=yc-amp*gc;costs[i,col]=float(np.mean(r*r))
    return costs,dict(background=b,amplitude=B,otsu_threshold=thr)

def summarize(records):
    summary={}
    for scope,rs in [('all',records),('excluding_explicit_unknown',[r for r in records if not r['unknown']])]:
        summary[scope]={}
        for method in METHODS:
            vs=[r['winners'][method] for r in rs]
            summary[scope][method]=dict(n=len(vs),mean_center_error=float(np.mean([v['center_error'] for v in vs])),median_volume_ratio=float(np.median([v['volume_ratio'] for v in vs])),volume_below_half=sum(v['volume_ratio']<.5 for v in vs),volume_above_double=sum(v['volume_ratio']>2 for v in vs),large_center_shift=sum(v['relative_center_error']>.5 for v in vs),exact_recheck_worse_than_reference=sum(not v['beats_reference_exact'] for v in vs),unchanged=sum(v['hypothesis_index']==0 for v in vs))
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--max-samples',type=int,default=12000);parser.add_argument('--include-neighbors',action='store_true');parser.add_argument('--cases',nargs='*');parser.add_argument('--limit-cells',type=int)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cases=input_manifest()
    if args.cases:cases=[c for c in cases if c['case'] in args.cases]
    (args.output/'input_manifest.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
    records=[];start=time.time()
    for case in cases:
        v=tifffile.imread(case['raw']);assert v.ndim==3
        cells=case['cells'][:args.limit_cells] if args.limit_cells else case['cells']
        for k,c in enumerate(cells):
            center=np.array(c['center']);T=np.array(c['tensor']);H,eq=hypotheses(center,T)
            xyz,y,ids=domain(v,H,None if args.include_neighbors else case['cells'],k,args.max_samples)
            if len(y)<10:raise ValueError('Empty local image domain')
            costs,normalization=cost_bank(xyz[ids],y[ids],H)
            wins=np.argmin(costs,axis=0);unique=sorted(set([0,*wins.tolist()]))
            # Recheck all selected winners on every voxel, not merely the grid sample.
            exact,fullnorm=cost_bank(xyz,y,[H[i] for i in unique]);ref=exact[unique.index(0)]
            out={}
            for j,method in enumerate(METHODS):
                win=int(wins[j]);h=H[win];error=float(np.linalg.norm((h['center']-center)*[1,1,4]))
                out[method]=dict(hypothesis_index=win,kind=h['kind'],center_error=error,relative_center_error=error/eq,volume_ratio=float(np.sqrt(np.linalg.det(h['tensor'])/np.linalg.det(T))),sampled_cost=float(costs[win,j]),sampled_reference_cost=float(costs[0,j]),exact_cost=float(exact[unique.index(win),j]),exact_reference_cost=float(ref[j]),beats_reference_exact=bool(exact[unique.index(win),j]<=ref[j]+1e-12),center=h['center'].tolist(),tensor=h['tensor'].tolist())
            records.append(dict(case=case['case'],name=c['name'],unknown=c['unknown'],roi_voxels=len(y),sampled_voxels=len(ids),hypothesis_count=len(H),normalization=normalization,exact_normalization=fullnorm,winners=out))
        payload=dict(protocol='oracle perturbation ranking, NOT detector accuracy or full lineage tracking',sampling=f'fixed deterministic up to {args.max_samples} voxel screen per ROI, selected winner and reference rechecked on all ROI voxels',neighbor_policy='unrestricted' if args.include_neighbors else 'other GT ellipsoid interiors excluded identically from all hypotheses; optimistic oracle isolation',geometry='raw TIFF SPD tensor; distance reported in (x,y,4z), not micrometers',costs=METHODS,gaussian_geometry_warning='Gaussian radii are brightness sigma, not a calibrated cell body boundary; do not interpret its volume as physical shape accuracy',gt_never_used_by_g2=True,production_modified=False,code_sha256=sha(__file__),elapsed_seconds=time.time()-start,hypotheses=sum(r['hypothesis_count'] for r in records),objective_evaluations=sum(r['hypothesis_count'] for r in records)*len(METHODS),summary=summarize(records),by_case={key:summarize([r for r in records if r['case']==key]) for key in sorted(set(r['case'] for r in records))},records=records)
        (args.output/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
        print(case['case'],len(cells),'cells',len(records),'total',round(time.time()-start,2),'seconds',flush=True)
    print(json.dumps(payload['summary'],indent=2),flush=True)

if __name__=='__main__':main()
