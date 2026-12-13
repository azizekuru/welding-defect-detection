"""Offline watershed support diagnostic; no API calls or test photographs.

Split oversized response components, keep original accepted components and
apply unchanged area/shape rules to the children. Audit labels only afterwards.
"""
import argparse
import contextlib
import csv
import html
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import prepare_selective_morphology as selective

ROOT=Path(__file__).resolve().parents[1]
prep=selective.prep
BASE_TRANSFORM=selective.transform


def rejection(mask,c):
    ys,xs=np.where(mask)
    if not len(xs):return ['empty'],None
    x,y=int(xs.min()),int(ys.min());bw,bh=int(xs.max()-x+1),int(ys.max()-y+1)
    area=len(xs);h,w=mask.shape;why=[]
    if not c['minimum_component_area']<=area<=c['maximum_component_area']:why.append('area')
    if max(bw,bh)>c['maximum_box_side']:why.append('box_size')
    if max(bw,bh)/min(bw,bh)>c['maximum_aspect_ratio']:why.append('elongation')
    if area/(bw*bh)<c['minimum_box_fill']:why.append('box_fill')
    m=c['border_margin']
    if x<m or y<m or x+bw>w-m or y+bh>h-m:why.append('image_border')
    return why,{'x':x,'y':y,'width':bw,'height':bh,'area':int(area)}


def split_parent(parent,settings):
    """Native-coordinate masks; no resizing or label-derived seeds."""
    ys,xs=np.where(parent);pad=settings['padding']
    x1,x2=int(xs.min()),int(xs.max()+1);y1,y2=int(ys.min()),int(ys.max()+1)
    local=np.pad(parent[y1:y2,x1:x2].astype(np.uint8),pad)
    distance=cv2.distanceTransform(local,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    k=settings['seed_neighborhood'];kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    maxima=(distance>=cv2.dilate(distance,kernel)-1e-6)&(distance>=settings['minimum_seed_distance'])&(local>0)
    n,seedlabels=cv2.connectedComponents(maxima.astype(np.uint8),connectivity=8)
    markers=np.ones(local.shape,np.int32);markers[local>0]=0;markers[maxima]=seedlabels[maxima]+1
    children=[];boundaries=np.zeros(parent.shape,bool);seeds=np.zeros(parent.shape,bool)
    roi=(slice(y1,y2),slice(x1,x2));inside=(slice(pad,-pad),slice(pad,-pad))
    seeds[roi]=maxima[inside]
    if n-1<2:return children,seeds,boundaries,n-1
    # OpenCV watershed uses image gradients, not scalar terrain height.
    # A flat foreground with a strong mask boundary lets the distance markers
    # divide joined regions without the inverted-distance gradient artifact.
    topography=np.where(local>0,0,255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(topography,cv2.COLOR_GRAY2BGR),markers)
    boundaries[roi]=((markers==-1)&(local>0))[inside]
    for label in range(2,n+1):
        basin=((markers==label)&(local>0))[inside]
        count,parts=cv2.connectedComponents(basin.astype(np.uint8),connectivity=8)
        for index in range(1,count):
            child=np.zeros(parent.shape,bool);child[roi]=parts==index;children.append(child)
    return children,seeds,boundaries,n-1


def transform(current,bounded,black,c,white=None):
    original,maps,components,stats=BASE_TRANSFORM(current,bounded,black,c,white)
    core=maps['accepted_core'].copy();extra=np.zeros_like(core);seedmap=np.zeros_like(core);boundaries=np.zeros_like(core)
    child_records=[];parents=0;split_count=0
    for polarity,response in [('dark',black),('bright',white)]:
        _,labels=cv2.connectedComponents((response>=c['response_threshold']).astype(np.uint8),connectivity=8)
        for component in components:
            if component['polarity']!=polarity or component['accepted']:continue
            if component['area']<=c['maximum_component_area'] and max(component['width'],component['height'])<=c['maximum_box_side']:continue
            parents+=1;parent=labels==component['component_id']
            children,seeds,lines,nseeds=split_parent(parent,c['watershed'])
            seedmap[seeds]=255;boundaries[lines]=255
            if nseeds>=2:split_count+=1
            child_records.append({'role':'parent_split','polarity':polarity,'parent_component_id':component['component_id'],
                'seed_count':nseeds,'child_count':len(children),'accepted':False})
            for index,child in enumerate(children,1):
                why,features=rejection(child,c)
                child_records.append({'role':'child','polarity':polarity,'parent_component_id':component['component_id'],
                    'child_index':index,'accepted':not why,'rejection_reasons':why,**(features or {})})
                if not why:extra[child]=255
    core=np.maximum(core,extra)
    k=c['context_dilation_size'];kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    support=cv2.dilate(core,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    k=c['feather_kernel_size'];weight=cv2.GaussianBlur(support.astype(np.float32)/255,(k,k),c['feather_sigma'],borderType=cv2.BORDER_REFLECT_101)
    weight[support==0]=0
    floating=current.astype(np.float32)+weight*(bounded.astype(np.float32)-current.astype(np.float32))
    candidate=prep.to_uint8(floating)
    if not np.array_equal(candidate[support==0],current[support==0]):raise ValueError('Changes outside support')
    if np.any((maps['accepted_core']>0)&(core==0)):raise ValueError('Original accepted support lost')
    maps.update(unsplit_core=maps['accepted_core'].copy(),unsplit_weight=maps['weight'].copy(),
        accepted_core=core,weight=prep.to_uint8(255*weight),new_child_core=extra,seeds=seedmap,watershed_boundaries=boundaries)
    stats.update(accepted_components=sum(r['accepted'] for r in components)+sum(r['accepted'] for r in child_records),
        all_components=len(components)+sum(r['role']=='child' for r in child_records),
        core_pixel_fraction=float(np.mean(core>0)),support_pixel_fraction=float(np.mean(support>0)),
        changed_pixel_fraction=float(np.mean(candidate!=current)),mean_absolute_change=float(np.abs(candidate.astype(float)-current).mean()),
        preclip_fraction=float(np.mean((floating<0)|(floating>255))),
        new_extreme_fraction=float(np.mean(((candidate==0)|(candidate==255))&((current>0)&(current<255)))),
        attempted_parents=parents,split_parents=split_count,new_accepted_children=sum(r['accepted'] for r in child_records),
        original_support_fraction=float(np.mean(maps['unsplit_weight']>0)))
    return candidate,maps,components+child_records,stats


def generate(args,write=False):
    # Reuse the image-only export/sealing machinery; restore the hook afterwards.
    old=selective.transform
    try:
        selective.transform=transform
        with contextlib.redirect_stdout(io.StringIO()):manifest,stats=selective.generate(args,write)
    finally:selective.transform=old
    print('VERIFIED/PREPARED: watershed splitting on 26 development queries; unchanged component rules and original accepted support retained. No API calls.',flush=True)
    return manifest,stats


def review(args):
    manifest,stats=generate(args,False);sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    source_review=json.loads((args.prepared/'review/review_manifest.json').read_bytes())
    if source_review['processing_manifest_sha256']!=manifest['source_preparation_sha256']:raise ValueError('Source review mismatch')
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    folder=args.output/'review';folder.mkdir(exist_ok=True);sections=[];rows=[];annotation_hashes=[]
    for sample in manifest['samples']:
        source=args.data/truth[sample]['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=truth[sample]['source_sha256']:raise ValueError('Source changed')
        original=prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        if not np.array_equal(original,cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)):raise ValueError('Native pixels changed')
        annotation=source.with_suffix('.json').read_bytes()
        expected=next(r['annotation_sha256'] for r in source_review['annotation_sources'] if r['sample_id']==sample)
        if prep.digest(annotation)!=expected:raise ValueError('Annotation changed')
        marked=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR);h,w=original.shape;present=set()
        masks={n:prep.load_image(args.output/'maps'/n/f'{sample}.png') for n in ('unsplit_weight','weight')}
        for index,b in enumerate(json.loads(annotation)['shapes']):
            p=np.asarray(b['points'],float);label=b['label']
            if b.get('shape_type')!='rectangle' or label not in selective.api.CLASSES or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Invalid annotation')
            lo=p.min(0);hi=p.max(0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid box')
            x1,y1=np.floor(lo).astype(int);x2,y2=np.ceil(hi).astype(int);present.add(label)
            cv2.rectangle(marked,(x1,y1),(min(w-1,x2),min(h-1,y2)),selective.morphology.refinement.COLORS[label],1)
            rows.append({'sample_id':sample,'box_index':index,'class':label,
                **{n+'_box_fraction':float(np.mean(mask[y1:y2,x1:x2]>0)) for n,mask in masks.items()}})
        if any((truth[sample][k]=='1')!=(k in present) for k in selective.api.CLASSES):raise ValueError('Label mismatch')
        annotation_hashes.append({'sample_id':sample,'sha256':expected})
        (folder/f'{sample}.annotated.png').write_bytes(prep.encode(marked))
        panels=[('Original + manual boxes: HUMAN ONLY',f'{sample}.annotated.png'),('Current photograph',f'../variants/current/{sample}.png'),
            ('Full bounded_5 photograph',f'../variants/bounded_5/{sample}.png'),('Unsplit support',f'../maps/unsplit_weight/{sample}.png'),
            ('Distance maxima: watershed seeds',f'../maps/seeds/{sample}.png'),('Watershed boundaries',f'../maps/watershed_boundaries/{sample}.png'),
            ('New accepted child components',f'../maps/new_child_core/{sample}.png'),('Split support',f'../maps/weight/{sample}.png'),
            ('Split-support photograph',f'../variants/selective_5/{sample}.png')]
        sections.append(f'<section id="{sample}"><h2>{sample}</h2><div class="grid">'+''.join(f'<figure><figcaption>{html.escape(title)}</figcaption><img src="{url}" alt="{html.escape(title)}"></figure>' for title,url in panels)+'</div></section>')
    aggregate={k:float(np.mean([r[k] for r in stats])) for k in stats[0] if k!='sample_id'}
    coverage={}
    for k in ('pore','deposit'):
        boxes=[r for r in rows if r['class']==k]
        coverage[k]={'boxes':len(boxes),'unsplit_any_support':sum(r['unsplit_weight_box_fraction']>0 for r in boxes),
            'split_any_support':sum(r['weight_box_fraction']>0 for r in boxes),
            'unsplit_at_least_half':sum(r['unsplit_weight_box_fraction']>=.5 for r in boxes),
            'split_at_least_half':sum(r['weight_box_fraction']>=.5 for r in boxes)}
    negative=[r for r in stats if truth[r['sample_id']]['has_annotated_defect']=='0']
    negative_support=[{'sample_id':r['sample_id'],'unsplit':r['original_support_fraction'],'split':r['support_pixel_fraction']} for r in negative]
    header='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Watershed incelemesi</title>
<style>body{font:16px system-ui;margin:24px;max-width:1800px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;background:#eee;overflow:auto}img{width:100%;image-rendering:pixelated}pre{white-space:pre-wrap}section{margin-top:30px}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>Mesafe donusumu + watershed: cevrimdisi bolge ayirma</h1>
<p>26 gelistirme goruntusu. Test veya yeni API istegi yok. Esik, alan ve sekil sinirlari onceki secici yontemle ayni. Kabul edilen eski bilesenler korunur. Yalnizca alan/kutu boyutu buyuk oldugu icin reddedilen bilesenler bolunmeye calisilir.</p>
<p>Her bagli bolgede mesafe donusumunun 5x5 komsuluktaki yerel maksimumlari cekirdekleri olusturur. En az iki cekirdek varsa ikilik tepki maskesine watershed uygulanir. Olusan parcalara ayni alan/sekil kurallari uygulanir. Watershed sinirlari kusur sinirlari degildir.</p>
<p>Daha fazla kutuya ulasmak basarili siniflandirma anlamina gelmez. Normal kaynak dokusu da kucuk parcalara ayrilabilir. Etiketsiz goruntulerdeki alan artisina da bakilmalidir. Kutular piksel maskesi degildir; kutu disindaki her pikseli yanlis alarm saymiyoruz. Bu fotograf icin LLM dogrulugu olculmedi.</p>'''
    audit={'processing':aggregate,'rectangle_support_diagnostic':coverage,'annotation_negative_image_support':negative_support}
    nav=' | '.join(f'<a href="#{s}">{s}</a>' for s in manifest['samples'])
    (folder/'index.html').write_text(header+'<pre>'+html.escape(json.dumps(audit,indent=2))+'</pre>'+nav+''.join(sections)+'</html>',encoding='utf-8')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/'rectangle_comparison.csv').write_text(stream.getvalue(),encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'human_only':True,'api_requests':0,'accuracy_evaluated':False,
        'processing_manifest_sha256':sealed,'annotation_sources':annotation_hashes,**audit},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review changed processing')
    print(json.dumps(audit,indent=2));print(f'Human-only review: {folder/"index.html"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=ROOT/'outputs/morphological-detail-v2')
    p.add_argument('--config',type=Path,default=ROOT/'configs/watershed_support_v2.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/watershed-support-v2')
    p.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--generate-only',action='store_true');mode.add_argument('--verify',action='store_true');mode.add_argument('--review',action='store_true')
    args=p.parse_args()
    if args.output.resolve() in {x.resolve() for x in (args.prepared,args.data)}:raise ValueError('Use separate output')
    if args.review:review(args)
    else:generate(args,args.generate_only)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
