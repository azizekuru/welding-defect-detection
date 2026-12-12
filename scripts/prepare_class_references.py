"""New class-specific references, disjoint from all earlier development/test groups."""
import argparse
import csv
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import prepare_classical_v2 as prep
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]


def pool(data,exclusion_paths):
    rows=[];invalid=set();fingerprints=[]
    for path in sorted(data.glob('*.jpg')):
        raw=path.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None:raise ValueError('Cannot decode source')
        h,w=im.shape;ann_raw=path.with_suffix('.json').read_bytes();ann=json.loads(ann_raw);boxes=[]
        group=path.stem.rsplit('_',1)[0]
        for sh in ann['shapes']:
            pts=np.asarray(sh['points'],float)
            if sh.get('shape_type')!='rectangle' or sh['label'] not in api.CLASSES or pts.shape!=(2,2) or not np.isfinite(pts).all():raise ValueError('Unsupported annotation')
            if not (0<=pts[0,0]<pts[1,0]<=w and 0<=pts[0,1]<pts[1,1]<=h):invalid.add(group)
            boxes.append({'label':sh['label'],'box':pts.ravel().tolist()})
        rows.append({'source_image':path.name,'group':group,'image':im,'boxes':boxes,'labels':{b['label'] for b in boxes},
            'source_sha256':api.digest(raw),'annotation_sha256':api.digest(ann_raw),
            'pixel_sha256':api.digest(f'{w}x{h}:'.encode()+im.tobytes())})
        fingerprints.append((path.name,api.digest(raw),api.digest(ann_raw)))
    if len(rows)!=2000:raise ValueError('Expected full low-resolution dataset')
    parent={r['group']:r['group'] for r in rows}
    def find(g):
        while parent[g]!=g:parent[g]=parent[parent[g]];g=parent[g]
        return g
    seen={}
    for r in rows:
        if r['pixel_sha256'] in seen:
            a,b=find(r['group']),find(seen[r['pixel_sha256']]);parent[max(a,b)]=min(a,b)
        seen[r['pixel_sha256']]=r['group']
    exposed=set();by_name={r['source_image']:r for r in rows};exclusions={}
    for path in exclusion_paths:
        exclusions[path.parent.name+'/'+path.name]=api.digest(path.read_bytes())
        with path.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                r=by_name[row['source_image']]
                if r['source_sha256']!=row['source_sha256'] or r['group']!=row['capture_group']:raise ValueError('Exposure/source mismatch')
                exposed.add(r['group'])
    excluded={find(g) for g in exposed|invalid}
    for r in rows:r['component']=find(r['group'])
    return [r for r in rows if r['component'] not in excluded],{
        'exclusion_manifest_sha256':exclusions,'dataset_fingerprint':api.digest(json.dumps(fingerprints).encode()),
        'excluded_components':len(excluded),'api_requests':0}


def frame(r,target,present,config):
    image=prep.transform(r['image'],config)[0]['illumination_clahe'];h,w=image.shape
    canvas=np.full((480,1100,3),247,np.uint8)
    cv2.putText(canvas,f'{target}: '+('PRESENT' if present else 'ABSENT')+' in reference annotations',(20,28),0,.65,(25,25,25),1,cv2.LINE_AA)
    factor=min(4,1060//w,190//h)
    if factor<1:raise ValueError('Reference too large')
    shown=cv2.cvtColor(cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    boxes=[b['box'] for b in r['boxes'] if b['label']==target]
    if bool(boxes)!=present:raise ValueError('Reference target label mismatch')
    if present:
        for x1,y1,x2,y2 in boxes:cv2.rectangle(shown,(int(x1*factor),int(y1*factor)),(min(w*factor-1,int(x2*factor)),min(h*factor-1,int(y2*factor))),(0,145,205),1)
    canvas[55:55+shown.shape[0],20:20+shown.shape[1]]=shown
    # Fixed cap: three largest target rectangles. Only reference annotations drive these crops.
    selected=sorted(boxes,key=lambda b:-((b[2]-b[0])*(b[3]-b[1])))[:3]
    for i,(x1,y1,x2,y2) in enumerate(selected):
        crop=image[max(0,math.floor(y1)-2):min(h,math.ceil(y2)+2),max(0,math.floor(x1)-2):min(w,math.ceil(x2)+2)]
        f=min(8,330//crop.shape[1],150//crop.shape[0]);left=20+360*i
        cv2.putText(canvas,'Target region, repeated pixels',(left,283),0,.43,(35,35,35),1,cv2.LINE_AA)
        patch=cv2.cvtColor(cv2.resize(crop,None,fx=f,fy=f,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        canvas[300:300+patch.shape[0],left:left+patch.shape[1]]=patch
    if not present:cv2.putText(canvas,'No annotation of THIS target. Other defect classes may be present.',(20,285),0,.55,(35,35,35),1,cv2.LINE_AA)
    cv2.putText(canvas,'Reference only. Boxes are target annotations, not a rule that every bright/dark region is defective.',(20,470),0,.48,(35,35,35),1,cv2.LINE_AA)
    return prep.encode(canvas)


def prepare(args,write=False):
    rows,metadata=pool(args.data,[ROOT/'outputs/development/reserved_development_images.csv',
        args.previous_holdout/'private_manifest.csv',args.completed_test/'private_manifest.csv'])
    rng=random.Random(46420261212);used=set();refs=[];exports=[]
    config=prep.load_config(ROOT/'configs/classical_v2.json')
    for target in api.CLASSES:
        candidates=[r for r in rows if r['component'] not in used and target in r['labels']]
        def size(r):return max((b['box'][2]-b['box'][0])*(b['box'][3]-b['box'][1]) for b in r['boxes'] if b['label']==target)
        candidates.sort(key=lambda r:(size(r),r['source_image']))
        chosen=[]
        # Three size bands from different capture/duplicate components.
        for band in range(3):
            options=[r for r in candidates[len(candidates)*band//3:len(candidates)*(band+1)//3] if r['component'] not in used]
            if not options:raise ValueError('Insufficient positive reference diversity')
            r=rng.choice(options);used.add(r['component']);chosen.append((r,True,'positive_size_band_'+str(band)))
        for negative_index in range(3):
            options=[r for r in rows if r['component'] not in used and target not in r['labels'] and (not r['labels'] if negative_index==0 else bool(r['labels']))]
            stratum='annotation_negative' if negative_index==0 else 'other_defects_without_target'
            if not options:
                options=[r for r in rows if r['component'] not in used and target not in r['labels']];stratum='target_absent_fallback'
            if not options:raise ValueError('Insufficient negative references')
            options.sort(key=lambda r:r['source_image']);r=rng.choice(options);used.add(r['component']);chosen.append((r,False,stratum))
        for i,(r,present,stratum) in enumerate(chosen,1):
            data=frame(r,target,present,config);relative=Path('references')/target/f'ref_{i}.png';exports.append((relative,data))
            refs.append({'target':target,'reference_index':i,'present':present,'selection_stratum':stratum,
                'source_image':r['source_image'],'component':r['component'],'source_sha256':r['source_sha256'],
                'annotation_sha256':r['annotation_sha256'],'pixel_sha256':r['pixel_sha256'],
                'labels':sorted(r['labels']),'sha256':api.digest(data),'relative_path':relative.as_posix()})
    html=('<!doctype html><html><meta charset="utf-8"><title>Class-specific references</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}img{max-width:100%}</style>'
        '<h1>New class-specific references</h1><p>Reference annotations only; all sources are separate from prior development/test groups. No query labels are shown.</p>'
        +''.join(f'<h2>{r["target"]} reference {r["reference_index"]}</h2><img src="../{r["relative_path"]}">' for r in refs)+'</html>')
    exports.append((Path('review/index.html'),html.encode()))
    manifest={'purpose':'class_specific_reference_bank_v1','phase':'development','references':refs,
        'preprocessing_config':config,'metadata':metadata,'query_annotations_used_for_references':False,
        'files':[{'relative_path':p.as_posix(),'sha256':api.digest(b)} for p,b in exports]}
    path=args.reference_inputs/'preparation_manifest.json'
    if args.reference_inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Reference bank differs; use a new versioned folder')
        for relative,data in exports:
            if (args.reference_inputs/relative).read_bytes()!=data:raise ValueError('Reference pixels changed')
    elif write:
        args.reference_inputs.mkdir(parents=True)
        for relative,data in exports:
            path2=args.reference_inputs/relative;path2.parent.mkdir(parents=True,exist_ok=True);path2.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:raise FileNotFoundError('Prepare the reference bank first')
    print('VERIFIED/PREPARED: 24 distinct new reference specimens, 3 positive + 3 negative per class; prior development and both tests excluded. No API calls.',flush=True)
    return manifest
