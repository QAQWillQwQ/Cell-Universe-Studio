#!/usr/bin/env python3
"""Lossless float32 edge chunks for research graphs, independent of ML and GT."""
from __future__ import annotations
import csv,gzip,hashlib,json,zlib
from pathlib import Path
import numpy as np

SCHEMA='g2_lossless_float32_chunks_v1'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def dump(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)

def write_feature_store(array,directory,feature_names,chunk_rows=8192,compression_level=3):
    """Transpose bytes within a chunk before zlib; no float rounding or filtering."""
    if array.ndim!=2 or array.shape[1]!=len(feature_names) or array.dtype!=np.dtype('float32'):
        raise ValueError('Expected a float32 matrix matching feature names')
    if chunk_rows<1 or not 0<=compression_level<=9:raise ValueError('Invalid storage settings')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    chunks=[];full=hashlib.sha256()
    for start in range(0,len(array),chunk_rows):
        current=np.asarray(array[start:start+chunk_rows],dtype='<f4',order='C')
        if not np.isfinite(current).all():raise ValueError('Nonfinite feature')
        canonical=current.tobytes(order='C');full.update(canonical)
        encoded=zlib.compress(current.view(np.uint8).reshape(len(current),len(feature_names),4).transpose(1,2,0).copy().tobytes(),compression_level)
        filename=f'{start:09d}.f32.zlib';(directory/filename).write_bytes(encoded)
        chunks.append(dict(start=start,rows=len(current),file=filename,encoded_sha256=hashlib.sha256(encoded).hexdigest(),raw_sha256=hashlib.sha256(canonical).hexdigest(),encoded_bytes=len(encoded)))
    record=dict(schema=SCHEMA,shape=list(array.shape),dtype='<f4',feature_names=list(feature_names),chunk_rows=chunk_rows,compression='zlib',compression_level=compression_level,shuffle='row,column,byte to column,byte,row',no_quantization=True,array_sha256=full.hexdigest(),chunks=chunks)
    dump(directory/'store.json',record)
    return directory/'store.json',record

def iter_feature_chunks(store,verify=True):
    store=Path(store);record=json.loads(store.read_text())
    if record['schema']!=SCHEMA or record['dtype']!='<f4' or record['shuffle']!='row,column,byte to column,byte,row' or record['no_quantization'] is not True:
        raise ValueError('Unsupported numeric feature storage')
    rows,columns=record['shape'];start=0;full=hashlib.sha256()
    for chunk in record['chunks']:
        if chunk['start']!=start or chunk['rows']<=0 or start+chunk['rows']>rows:
            raise ValueError('Missing, repeated or out-of-order feature chunk')
        p=store.parent/chunk['file']
        if p.parent.resolve()!=store.parent.resolve():raise ValueError('Unsafe feature chunk path')
        encoded=p.read_bytes()
        if len(encoded)!=chunk['encoded_bytes'] or (verify and hashlib.sha256(encoded).hexdigest()!=chunk['encoded_sha256']):raise ValueError('Encoded feature chunk changed')
        shuffled=zlib.decompress(encoded);count=chunk['rows']
        if len(shuffled)!=count*columns*4:raise ValueError('Decoded chunk byte count differs')
        value=np.frombuffer(shuffled,dtype=np.uint8).reshape(columns,4,count).transpose(2,0,1).copy().view('<f4').reshape(count,columns)
        raw=value.tobytes(order='C');full.update(raw)
        if not np.isfinite(value).all() or (verify and hashlib.sha256(raw).hexdigest()!=chunk['raw_sha256']):raise ValueError('Raw feature chunk differs')
        yield start,value
        start+=count
    if start!=rows or (verify and full.hexdigest()!=record['array_sha256']):raise ValueError('Incomplete feature matrix')

def load_graph(entry,edge_scratch=None):
    """Read one research frame. Optional .npy scratch keeps raw edges disk-backed.

    The returned features are unnormalized. No frame subset or target is selected.
    Existing legacy CSV loaders must explicitly opt into this new storage schema.
    """
    if entry['storage_format']!='g2_lossless_numeric_graph_v1':raise ValueError('Not a numeric graph')
    fields=[('node_csv','node_sha256'),('node_features_npy','node_features_sha256'),('edge_endpoints_npy','edge_endpoints_sha256'),('edge_store','edge_sha256')]
    for path_field,digest_field in fields:
        if sha(entry[path_field])!=entry[digest_field]:raise ValueError('Graph file changed: '+path_field)
    nodes=np.load(entry['node_features_npy'],mmap_mode='r',allow_pickle=False);endpoints=np.load(entry['edge_endpoints_npy'],mmap_mode='r',allow_pickle=False)
    if nodes.shape!=(entry['candidates'],len(entry['node_feature_names'])) or nodes.dtype!=np.float32:raise ValueError('Node array shape/type differs')
    if endpoints.shape!=(entry['edges'],2) or endpoints.dtype!=np.int64:raise ValueError('Endpoint shape/type differs')
    spec=json.loads(Path(entry['edge_store']).read_text());shape=tuple(spec['shape'])
    if shape!=(entry['edges'],len(entry['edge_feature_names'])) or spec['feature_names']!=entry['edge_feature_names']:raise ValueError('Edge feature schema differs')
    edge=np.lib.format.open_memmap(edge_scratch,mode='w+',dtype=np.float32,shape=shape) if edge_scratch else np.empty(shape,np.float32)
    for start,chunk in iter_feature_chunks(entry['edge_store']):edge[start:start+len(chunk)]=chunk
    if edge_scratch:edge.flush()
    with gzip.open(entry['node_csv'],'rt',newline='') as stream:metadata=list(csv.DictReader(stream))
    if len(metadata)!=len(nodes):raise ValueError('Node metadata count differs')
    if metadata and list(metadata[0])!=['candidate_id','x','y','z','is_original','original_row_1based']:raise ValueError('Node metadata schema differs')
    context=np.array(entry['frame_features'],np.float32)
    if context.shape!=(19,) or not np.isfinite(context).all() or not np.isfinite(nodes).all():raise ValueError('Invalid node or frame features')
    ids=np.array([int(r['candidate_id']) for r in metadata],np.int64)
    if len(set(ids))!=len(ids) or (len(endpoints) and (endpoints.min()<0 or endpoints.max()>=len(nodes))):raise ValueError('Invalid graph indices')
    return dict(node_features=nodes,edge_features=edge,edge_endpoints=endpoints,frame_features=context,candidate_ids=ids,points=np.array([[float(r[k]) for k in 'xyz'] for r in metadata]),is_original=np.array([int(r['is_original']) for r in metadata]),original_row_1based=np.array([int(r['original_row_1based']) for r in metadata]))
