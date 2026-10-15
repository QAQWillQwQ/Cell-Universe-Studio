#!/usr/bin/env python3
"""GT localized, oracle one-body vs two-body stress test. Not a lineage tracker."""
from pathlib import Path
import argparse,json,time
import numpy as np
import tifffile
from skimage.filters import threshold_otsu
from study_hayes_3d_residual import ROOT,sha,hypotheses,domain

OUT=ROOT/'C++/tmp/hayes3d_20261005/topology'
METHODS=['absolute_max','squared_max','binary_otsu','fitted_levels']

def merged(cs):
    weights=np.array([np.sqrt(np.linalg.det(c['tensor'])) for c in cs]);weights/=weights.sum()
    center=sum(w*np.array(c['center']) for w,c in zip(weights,cs))
    T=sum(w*(np.array(c['tensor'])+5*np.outer(np.array(c['center'])-center,np.array(c['center'])-center)) for w,c in zip(weights,cs))
    return center,T

def double_bank(c,T):
    S=np.diag([1.,1.,4.]);invS=np.linalg.inv(S);e,R=np.linalg.eigh(S@T@S);r=np.sqrt(e)
    bank=[]
    for axis in range(3):
        for separation in [.35,.6,.85]:
            for shortening in [.5,.65,.8]:
                for width in [.75,1.]:
                    radii=r*width;radii[axis]=r[axis]*shortening
                    childT=invS@R@np.diag(radii*radii)@R.T@invS
                    offset=invS@R[:,axis]*r[axis]*separation
                    bank.append([dict(center=c-offset,tensor=childT),dict(center=c+offset,tensor=childT)])
    return bank

def score(x,y,bank):
    b=float(np.median(y));B=max(float(y.max()-b),1e-6);v=(y-b)/B;binary=y>threshold_otsu(y)
    vals=[]
    for hs in bank:
        mask=np.zeros(len(y),bool)
        for h in hs:
            d=x-h['center'];mask |= np.einsum('ni,ij,nj->n',d,np.linalg.inv(h['tensor']),d)<=1
        g=mask.astype(float);diff=g-v
        gc=g-g.mean();yc=v-v.mean();den=gc@gc;amp=max(0.,float(gc@yc)/float(den)) if den>1e-12 else 0.
        vals.append([np.abs(diff).mean(),np.mean(diff*diff),np.mean(mask!=binary),np.mean((yc-amp*gc)**2)])
    return np.asarray(vals)

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--max-samples',type=int,default=18000)
    args=parser.parse_args();OUT=args.output;OUT.mkdir(exist_ok=True)
    m=json.loads((OUT.parent/'lineage/gt_manifest.json').read_text());cues=json.loads((OUT.parent/'lineage/division_cues.json').read_text())
    rows={(r['frame'],r['node_id']):r for r in m['rows']}
    frames={r['frame']:r['path'] for r in m['raw_frames']}
    records=[];start=time.time();cache={}
    tests=[]
    for r in cues['positive_records']:
        tests.append(dict(frame=r['frame']+1,ids=r['daughter_ids'],label=1,name=r['event_id']))
    for r in cues['negative_records']:
        if r['track_ever_explicit_unknown']:continue
        tests.append(dict(frame=r['frame']+1,ids=[r['node_id']],label=0,name=r['node_id']))
    tests.sort(key=lambda x:x['frame'])
    for k,test in enumerate(tests):
        f=test['frame']
        if f not in cache:cache={f:tifffile.imread(frames[f])}
        cs=[dict(center=np.array(rows[f,i]['raw_xyz']),tensor=np.array(rows[f,i]['raw_shape_tensor'])) for i in test['ids']]
        c,T=merged(cs);H,_=hypotheses(c,T);pairs=double_bank(c,T)
        allH=H+[h for pair in pairs for h in pair]
        other=[dict(center=r['raw_xyz'],tensor=r['raw_shape_tensor']) for r in m['rows'] if r['frame']==f and r['node_id'] not in test['ids']]
        x,y,ids=domain(cache[f],allH,other,-1,args.max_samples)
        bank=[[h] for h in H]+pairs;cost=score(x[ids],y[ids],bank)
        one=np.min(cost[:len(H)],axis=0);two=np.min(cost[len(H):],axis=0)
        # Exact image score only for each winning one/two hypothesis, same full ROI.
        unique=sorted(set(np.argmin(cost[:len(H)],axis=0).tolist()+ (np.argmin(cost[len(H):],axis=0)+len(H)).tolist()))
        exact=score(x,y,[bank[i] for i in unique])
        winners={}
        for j,method in enumerate(METHODS):
            i1=int(np.argmin(cost[:len(H),j]));i2=int(np.argmin(cost[len(H):,j])+len(H))
            a=float(exact[unique.index(i1),j]);b=float(exact[unique.index(i2),j]);winners[method]=dict(one_cost=a,two_cost=b,two_preferred=b<a-1e-12,relative_gain=(a-b)/max(abs(a),1e-12))
        # A partition into two independently named half masks has identical union.
        d=x-c;full=np.einsum('ni,ij,nj->n',d,np.linalg.inv(T),d)<=1
        left=full & (x[:,0]<=c[0]);right=full & (x[:,0]>c[0]);assert np.array_equal(full,left|right)
        records.append(dict(**test,voxels=len(y),sampled=len(ids),one_candidates=len(H),two_candidates=len(pairs),winners=winners,one_vs_two_disjoint_partition_image_identical=True))
        if (k+1)%15==0:print(k+1,len(tests),round(time.time()-start,1),flush=True)
    summary={}
    for method in METHODS:
        pos=[r for r in records if r['label']==1];neg=[r for r in records if r['label']==0]
        ps=np.array([r['winners'][method]['relative_gain'] for r in pos]);ns=np.array([r['winners'][method]['relative_gain'] for r in neg])
        auc=float(np.mean((ps[:,None]>ns)+(ps[:,None]==ns)*.5))
        summary[method]=dict(positive_count=len(pos),true_divisions_two_preferred=sum(r['winners'][method]['two_preferred'] for r in pos),negative_count=len(neg),continuations_two_preferred=sum(r['winners'][method]['two_preferred'] for r in neg),auc=auc)
    output=dict(protocol='oracle localized one-vs-two image ranking; current GT determines evaluation ROI/reference shape only; NOT automatic lineage accuracy',candidates='90 single ellipsoids vs 54 symmetric identical daughter pairs around same moment reference; all parameters fixed a priori; true GT daughter shapes NOT injected as candidates',cost_domain='same fixed ROI excluding other GT ellipsoid interiors identically, optimistic isolation',sample_policy=f'Up to {args.max_samples} deterministic common voxel screen; winning one/two scores recomputed on all voxels',identity_example='Partition equality uses arbitrary half masks, not two full ellipsoids. It demonstrates label blindness of union rendering, not exact equivalence of the ellipsoid family',penalty='none; raw residual only, no tuned division prior',units='raw TIFF geometry, 4z for proposal search',source_gt_sha256=m['source_sha256'],code_sha256=sha(__file__),summary=summary,records=records,elapsed_seconds=time.time()-start)
    (OUT/'results.json').write_text(json.dumps(output,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
