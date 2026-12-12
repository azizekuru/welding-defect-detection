"""Annotation-blind dark/bright proposals, followed by separate offline box audit.

--generate-only reads anonymous development PNGs and settings only: no labels,
source annotation JSON or model responses. --evaluate requires sealed generation
outputs, then reads annotations for coverage/overlap auditing and human review.
No API calls or defect classifications are made by either mode.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from prepare_classical_v2 import load_image, encode, digest

ROOT=Path(__file__).resolve().parents[1]
REFERENCES={'dev_011','dev_019','dev_022','dev_023'}
SAMPLES=tuple(f'dev_{i:03d}' for i in range(1,31) if f'dev_{i:03d}' not in REFERENCES)


def area(box):
    return max(0,box[2]-box[0])*max(0,box[3]-box[1])


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def iou(a,b):
    overlap=intersection(a,b);union=area(a)+area(b)-overlap
    return overlap/union if union else 0.0


def propose(image,c):
    """Pure image/settings function. Coordinates use half-open pixel rectangles."""
    if image.ndim!=2 or image.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale')
    h,w=image.shape;pixels=h*w;b=c['bilateral']
    smooth=cv2.bilateralFilter(image,b['diameter'],b['sigma_color'],b['sigma_space'],borderType=cv2.BORDER_REFLECT_101)
    responses={name:np.zeros_like(image) for name in ('dark_detail','bright_detail')}
    for size in c['morphology_kernels']:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        for name,op in [('dark_detail',cv2.MORPH_BLACKHAT),('bright_detail',cv2.MORPH_TOPHAT)]:
            responses[name]=np.maximum(responses[name],cv2.morphologyEx(smooth,op,kernel,borderType=cv2.BORDER_REFLECT_101))
    masks={};thresholds={};pool=[]
    for name,response in responses.items():
        threshold,_=cv2.threshold(response,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
        threshold=max(c['minimum_response'],float(threshold));thresholds[name]=threshold
        mask=np.where(response>threshold,255,0).astype(np.uint8);masks[name]=mask
        number,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,connectivity=8,ltype=cv2.CV_32S)
        for index in range(1,number):
            x,y,bw,bh,n=map(int,stats[index]);fill=n/(bw*bh)
            if not (c['minimum_component_area']<=n<=pixels*c['maximum_component_area_fraction']):continue
            if n>pixels*c.get('maximum_area_by_kind',{}).get(name,c['maximum_component_area_fraction']):continue
            if bw*bh>pixels*c['maximum_bbox_area_fraction'] or bw>w*c['maximum_width_fraction'] or bh>h*c['maximum_height_fraction']:continue
            if max(bw/bh,bh/bw)>c['maximum_aspect_ratio'] or fill<c['minimum_fill_ratio']:continue
            if max(bw/bh,bh/bw)>c.get('maximum_aspect_by_kind',{}).get(name,c['maximum_aspect_ratio']):continue
            if fill<c.get('minimum_fill_by_kind',{}).get(name,c['minimum_fill_ratio']):continue
            values=response[labels==index];peak=float(values.max());mean=float(values.mean())
            border=x==0 or y==0 or x+bw==w or y+bh==h
            if border and c.get('reject_border_touching',False):continue
            score=(peak+mean+5*math.log1p(n))*(c['border_score_factor'] if border else 1)
            if 'score_fill_power' in c:score*=fill**c['score_fill_power']
            pad=c['context_padding'];crop=[max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)]
            if area(crop)>pixels*c['maximum_crop_area_fraction']:continue
            pool.append({'kind':name,'component_box':[x,y,x+bw,y+bh],'crop_box':crop,
                         'component_area':n,'fill_ratio':fill,'aspect_ratio':bw/bh,
                         'peak_response':peak,'mean_response':mean,'score':score,
                         'centroid':[float(v) for v in centroids[index]],'touches_border':border})
    pool.sort(key=lambda r:(-r['score'],r['kind'],r['component_box']))
    selected=[];per_kind={k:0 for k in responses};union=np.zeros(image.shape,np.uint8)
    for record in pool:
        if len(selected)>=c['maximum_total']:break
        if per_kind[record['kind']]>=c['maximum_per_polarity']:continue
        distance=max(4,w*c.get('minimum_center_distance_fraction',0)) if c.get('minimum_center_distance_fraction',0)>0 else 0
        if distance and any(math.dist(record['centroid'],r['centroid'])<distance for r in selected):continue
        if any(iou(record['crop_box'],r['crop_box'])>c['nms_iou'] for r in selected):continue
        trial=union.copy();x1,y1,x2,y2=record['crop_box'];trial[y1:y2,x1:x2]=1
        if float(trial.mean())>c['maximum_union_crop_fraction']:continue
        record={**record,'proposal_id':f'r{len(selected)+1:02d}'}
        selected.append(record);per_kind[record['kind']]+=1;union=trial
    return selected,responses,masks,{'thresholds':thresholds,'eligible_components':len(pool),
                                     'union_crop_fraction':float(union.mean())}


def settings(path):
    c=json.loads(path.read_bytes())
    if c['version'] not in ('region-proposals-v1','region-proposals-v2') or c['maximum_total']!=6 or c['maximum_per_polarity']!=3:
        raise ValueError('Use the versioned initial proposal configuration')
    if c['morphology_kernels']!=[5,9] or c['minimum_component_area']<1 or not 0<c['maximum_union_crop_fraction']<=.5:
        raise ValueError('Invalid proposal settings')
    return c


def generate(args,write=False):
    c=settings(args.config);records=[];exports=[]
    for sample in SAMPLES:
        original_path=args.input/f'{sample}.png';processed_path=args.processed/f'{sample}.png'
        original=load_image(original_path);processed=load_image(processed_path)
        if original.shape!=processed.shape:raise ValueError('Original/processed shapes differ')
        proposals,responses,masks,details=propose(original,c)
        for name,image in [*responses.items(),*((k+'_mask',v) for k,v in masks.items())]:
            exports.append((Path('maps')/name/f'{sample}.png',encode(image)))
        for r in proposals:
            x1,y1,x2,y2=r['crop_box']
            for name,image in [('original',original),('processed',processed)]:
                data=encode(image[y1:y2,x1:x2]);relative=Path('crops')/name/f'{sample}_{r["proposal_id"]}.png'
                exports.append((relative,data));r[name+'_crop']={'relative_path':relative.as_posix(),'sha256':digest(data)}
        records.append({'sample_id':sample,'width':original.shape[1],'height':original.shape[0],
                        'original_sha256':digest(original_path.read_bytes()),'processed_sha256':digest(processed_path.read_bytes()),
                        'proposals':proposals,**details})
    manifest={'purpose':'annotation_blind_development_region_proposals','phase':'development',
              'settings':c,'samples':list(SAMPLES),'reference_ids_excluded':sorted(REFERENCES),
              'annotations_used':False,'model_predictions_used':False,'api_requests':0,
              'coordinate_convention':'half-open [x1,y1,x2,y2]; crops retain native pixels',
              'opencv_version':cv2.__version__,'numpy_version':np.__version__,'images':records,
              'files':[{'relative_path':p.as_posix(),'sha256':digest(data)} for p,data in exports]}
    path=args.output/'proposal_manifest.json'
    if args.output.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing proposals differ; use a new versioned output')
        for relative,data in exports:
            if (args.output/relative).read_bytes()!=data:raise ValueError(f'Proposal file changed: {relative}')
        print('VERIFIED: annotation-blind proposal generation and native crops.',flush=True)
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in exports:
            target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('GENERATED before any annotation read: '+str(sum(len(r['proposals']) for r in records))+' proposals on 26 development images. No API calls.',flush=True)
    else:raise FileNotFoundError('Run --generate-only first')
    return manifest


def matching_count(gt,proposals,threshold):
    edges=[[j for j,p in sorted(enumerate(proposals),key=lambda pair:-iou(g,pair[1]['component_box']))
            if iou(g,p['component_box'])>=threshold] for g in gt]
    matched={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in matched or augment(matched[j],seen):matched[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(gt)))


def review(sample,original,processed,record,boxes):
    canvas=np.full((810,1800,3),247,np.uint8);h,w=original.shape;factor=max(1,min(560//w,180//h))
    raw=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR);automatic=raw.copy();manual=raw.copy()
    for r in record['proposals']:
        x1,y1,x2,y2=r['crop_box'];cv2.rectangle(automatic,(x1,y1),(x2-1,y2-1),(0,150,220),1)
    colors={'pore':(30,70,220),'deposit':(0,170,190),'discontinuity':(210,130,0),'stain':(180,50,170)}
    panels=[]
    for box in boxes:
        x1,y1,x2,y2=np.rint(box['box']).astype(int);cv2.rectangle(manual,(x1,y1),(x2,y2),colors[box['label']],1)
    panels=[('Original: no boxes',raw),('Automatic crop proposals: ORANGE',automatic),('Manual boxes: human audit only',manual)]
    cv2.putText(canvas,f'{sample} | {len(record["proposals"])} proposals | union crop area {record["union_crop_fraction"]:.1%}',(20,28),0,.65,(30,30,30),1,cv2.LINE_AA)
    for i,(title,image) in enumerate(panels):
        x=i*600+15;cv2.putText(canvas,title,(x,63),0,.48,(30,30,30),1,cv2.LINE_AA)
        shown=cv2.resize(image,(w*factor,h*factor),interpolation=cv2.INTER_NEAREST)
        canvas[85:85+shown.shape[0],x:x+shown.shape[1]]=shown
    cv2.putText(canvas,'Native original/processed crops below; integer nearest-neighbour enlargement for human inspection only.',(20,300),0,.52,(30,30,30),1,cv2.LINE_AA)
    for i,r in enumerate(record['proposals']):
        x=(i%3)*600+15;y=(i//3)*225+340
        cv2.putText(canvas,f'{r["proposal_id"]} {r["kind"]} | component area {r["component_area"]}',(x,y),0,.46,(30,30,30),1,cv2.LINE_AA)
        x1,y1,x2,y2=r['crop_box'];a=original[y1:y2,x1:x2];b=processed[y1:y2,x1:x2]
        for j,im in enumerate([a,b]):
            f=max(1,min(270//im.shape[1],165//im.shape[0]));shown=cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_NEAREST)
            left=x+j*290;canvas[y+20:y+20+shown.shape[0],left:left+shown.shape[1]]=cv2.cvtColor(shown,cv2.COLOR_GRAY2BGR)
    cv2.putText(canvas,'Human audit only. Proposals are NOT defect predictions. Manual annotations never drive candidate generation.',(20,795),0,.5,(40,40,140),1,cv2.LINE_AA)
    return canvas


def evaluate(args):
    manifest=generate(args,write=False)  # Recompute/reseal before reading labels.
    sealed_hash=digest((args.output/'proposal_manifest.json').read_bytes())
    truth=list(csv.DictReader(args.truth.open(encoding='utf-8')))
    lookup={r['sample_id']:r for r in truth}
    if len(lookup)!=len(truth):raise ValueError('Duplicate private IDs')
    totals={k:{'boxes':0,'crop_coverage50':0,'component_iou25_one_to_one':0,'component_iou50_one_to_one':0,
               'positive_images':0,'images_with_any_covered_box':0} for k in ['pore','deposit']}
    rows=[];negative=[];all_proposals=0;matched_any=0
    review_folder=args.output/'review';review_folder.mkdir(exist_ok=True)
    for record in manifest['images']:
        s=record['sample_id'];row=lookup[s];source=args.data/row['source_image']
        original=load_image(args.input/f'{s}.png');processed=load_image(args.processed/f'{s}.png')
        decoded=cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if digest(source.read_bytes())!=row['source_sha256'] or not np.array_equal(decoded,original):raise ValueError('Source identity differs')
        annotation_bytes=source.with_suffix('.json').read_bytes();annotation=json.loads(annotation_bytes)
        boxes=[]
        for sh in annotation['shapes']:
            pts=np.asarray(sh['points'],float)
            if sh.get('shape_type')!='rectangle' or sh['label'] not in ['pore','deposit','discontinuity','stain'] or pts.shape!=(2,2) or not np.isfinite(pts).all():raise ValueError('Unsupported annotation')
            low=np.minimum(pts[0],pts[1]);high=np.maximum(pts[0],pts[1]);h,w=original.shape
            if (low<0).any() or high[0]>w or high[1]>h or (high<=low).any():raise ValueError('Invalid annotation; no correction applied')
            boxes.append({'label':sh['label'],'box':[float(low[0]),float(low[1]),float(high[0]),float(high[1])]})
        labels={b['label'] for b in boxes}
        if any((row[k]=='1')!=(k in labels) for k in ['pore','deposit','discontinuity','stain']):raise ValueError('Image labels disagree with raw boxes')
        proposals=record['proposals'];all_proposals+=len(proposals)
        overlap_count=sum(any(iou(p['component_box'],b['box'])>=.25 for b in boxes) for p in proposals);matched_any+=overlap_count
        item={'sample_id':s,'proposals':len(proposals),'crop_union_fraction':record['union_crop_fraction'],
              'components_overlapping_any_annotation_iou25':overlap_count,'annotation_sha256':digest(annotation_bytes)}
        for label,t in totals.items():
            gt=[b['box'] for b in boxes if b['label']==label]
            covered=sum(any(intersection(g,p['crop_box'])/area(g)>=.5 for p in proposals) for g in gt)
            count25=matching_count(gt,proposals,.25);count50=matching_count(gt,proposals,.5)
            t['boxes']+=len(gt);t['crop_coverage50']+=covered;t['component_iou25_one_to_one']+=count25;t['component_iou50_one_to_one']+=count50
            t['positive_images']+=bool(gt);t['images_with_any_covered_box']+=bool(covered)
            item.update({label+'_boxes':len(gt),label+'_crop_coverage50':covered,label+'_component_iou25':count25,label+'_component_iou50':count50})
        if not boxes:negative.append({'sample_id':s,'proposals':len(proposals),'crop_union_fraction':record['union_crop_fraction']})
        rows.append(item)
        (review_folder/f'{s}.jpg').write_bytes(encode(review(s,original,processed,record,boxes),'.jpg'))
    if digest((args.output/'proposal_manifest.json').read_bytes())!=sealed_hash:raise ValueError('Audit changed proposal inputs')
    summary={'purpose':'offline_development_proposal_audit','classification_accuracy_evaluated':False,'api_requests':0,
             'proposal_manifest_sha256':sealed_hash,'images':len(rows),'total_proposals':all_proposals,
             'components_overlapping_any_annotation_iou25':matched_any,
             'components_unmatched_at_iou25':all_proposals-matched_any,
             'mean_union_crop_fraction':sum(r['crop_union_fraction'] for r in rows)/len(rows),
             'targets':totals,'annotation_negative_images':negative,
             'limitations':'Bounding-box proxies only, not pixel masks, normal-region truth or defect classification. Fixed candidate/crop budgets. Development only.'}
    folder=args.output/'evaluation';folder.mkdir(exist_ok=True)
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (folder/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Offline candidate-region audit','','No API calls; no defect classification or final-test accuracy.',
           f'{len(rows)} development images; {all_proposals} proposals; mean union crop area {summary["mean_union_crop_fraction"]:.1%}.','',
           '| Target | Boxes | Covered >=50% by a crop | Component IoU >=0.25 (one-to-one) | Component IoU >=0.50 | Positive images with any covered box |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for k,t in totals.items():lines.append(f'| {k} | {t["boxes"]} | {t["crop_coverage50"]}/{t["boxes"]} | {t["component_iou25_one_to_one"]}/{t["boxes"]} | {t["component_iou50_one_to_one"]}/{t["boxes"]} | {t["images_with_any_covered_box"]}/{t["positive_images"]} |')
    lines+=['',f'{matched_any}/{all_proposals} component boxes overlap any of the four annotated classes at IoU >=0.25. Unmatched proposals are not proven normal regions.',
            'Crop coverage can exceed strict component localization. Larger context crops contain normal material; interpret coverage together with crop-area and count budgets.',
            'Only pore/deposit small-region proposals are targeted; discontinuity/stain are not classified by this algorithm. Full photographs must remain available in any later LLM experiment.',
            'A zero-proposal image is not a good-weld prediction. Annotation-negative images can still produce candidates.',
            '', 'Annotation-negative candidate burden:',*['- '+json.dumps(r) for r in negative]]
    (folder/'audit.md').write_text('\n'.join(lines),encoding='utf-8')
    html='<!doctype html><html lang="en"><meta charset="utf-8"><title>Candidate region audit</title><style>body{font:16px system-ui;max-width:1800px;margin:24px auto;padding:16px}img{max-width:100%}</style><h1>Candidate-region audit: HUMAN ONLY</h1><p>Orange: automatic crops. Coloured manual boxes are for offline comparison only. Crops below: original on left, processed on right. No defect labels were used to generate candidates.</p>'+''.join(f'<h2>{s}</h2><img src="{s}.jpg" alt="Candidate audit {s}">' for s in SAMPLES)+'</html>'
    (review_folder/'index.html').write_text(html,encoding='utf-8')
    print('\n'.join(lines[:10]));print(f'Audit: {(folder/"audit.md").resolve()}');print(f'Human review: {(review_folder/"index.html").resolve()}')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'outputs/development/images')
    parser.add_argument('--processed',type=Path,default=ROOT/'outputs/classical-v2/variants/illumination_clahe')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/region_proposals_v1.json')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/region-proposals-v1')
    parser.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    parser.add_argument('--generate-only',action='store_true');parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    if args.generate_only==args.evaluate:raise ValueError('Choose --generate-only or --evaluate')
    if args.output.resolve() in {p.resolve() for p in (args.input,args.processed,args.data)}:raise ValueError('Use a separate output folder')
    if args.generate_only:generate(args,write=True)
    else:evaluate(args)


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
