"""Image-only weld ROI hypothesis and separate human crop-safety audit.

No API calls. Missing a box is reported, never repaired using annotations.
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
import prepare_morphological_detail as morphology

ROOT=Path(__file__).resolve().parents[1]
prep=morphology.prep


def propose(original,c):
    if original.dtype!=np.uint8 or original.ndim!=2:raise ValueError('Expected native grayscale image')
    if c['version']!='weld-roi-v1':raise ValueError('Unexpected ROI recipe')
    h,w=original.shape
    k=c['gaussian_kernel'];smooth=cv2.GaussianBlur(original,(k,k),c['gaussian_sigma'],borderType=cv2.BORDER_REFLECT_101)
    threshold,binary=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    k=c['closing_kernel'];closed=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)),borderType=cv2.BORDER_REFLECT_101)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(closed,connectivity=8,ltype=cv2.CV_32S)
    selected=np.zeros_like(original);reasons=[];component=None;roi=[0,0,w,h]
    if float(np.percentile(original,95)-np.percentile(original,5))<c['minimum_intensity_span']:reasons.append('low_contrast')
    if n<2:reasons.append('no_component')
    else:
        index=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));x,y,bw,bh,area=map(int,stats[index]);cx,cy=map(float,centroids[index])
        selected[labels==index]=255;component={'x':x,'y':y,'width':bw,'height':bh,'area':area,'centroid':[cx,cy]}
        if area/(h*w)<c['minimum_component_area_fraction']:reasons.append('small_component')
        if bw/w<c['minimum_width_fraction'] or bh/h<c['minimum_height_fraction']:reasons.append('insufficient_extent')
        if abs(cx-(w-1)/2)/w>c['maximum_center_offset_fraction'] or abs(cy-(h-1)/2)/h>c['maximum_center_offset_fraction']:reasons.append('off_center')
        pad=c['context_pixels'];candidate=[max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)]
        if (candidate[2]-candidate[0])*(candidate[3]-candidate[1])/(w*h)<c['minimum_crop_area_fraction']:reasons.append('crop_too_small')
        if not reasons:roi=candidate
    x1,y1,x2,y2=roi;mask=np.zeros_like(original);mask[y1:y2,x1:x2]=255
    record={'roi_xyxy':roi,'coordinate_convention':'half-open native pixel rectangle','fallback_full_image':bool(reasons),
        'fallback_reasons':reasons,'selected_component':component,'otsu_threshold':float(threshold),
        'removed_area_fraction':1-(x2-x1)*(y2-y1)/(w*h),'source_width':w,'source_height':h}
    return record,{'threshold':binary,'closed':closed,'selected_component':selected,'roi_mask':mask}


def generate(args,write=False):
    old=argparse.Namespace(input=ROOT/'outputs/development/images',baseline=ROOT/'outputs/classical-v2/variants/illumination_clahe',
        baseline_config=ROOT/'configs/classical_refinement_v3.json',config=ROOT/'configs/morphological_detail_v2.json',output=args.prepared)
    with contextlib.redirect_stdout(io.StringIO()):source,_=morphology.generate(old,False)
    config=json.loads(args.config.read_bytes());files=[];records=[]
    for sample in source['samples']:
        original=prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        current=prep.load_image(args.prepared/'variants/current'/f'{sample}.png')
        record,maps=propose(original,config);x1,y1,x2,y2=record['roi_xyxy']
        crop=current[y1:y2,x1:x2].copy();neutral=current.copy();neutral[maps['roi_mask']==0]=config['neutral_gray']
        if not np.array_equal(crop,current[y1:y2,x1:x2]):raise ValueError('Crop changed retained pixels')
        records.append({'sample_id':sample,'source_sha256':prep.digest((ROOT/'outputs/development/images'/f'{sample}.png').read_bytes()),**record})
        for kind,group in [('variants',{'current':current,'crop':crop,'neutral_background':neutral}),('maps',maps)]:
            for name,image in group.items():files.append((Path(kind)/name/f'{sample}.png',prep.encode(image)))
    files.append((Path('regions.json'),(json.dumps(records,indent=2)+'\n').encode()))
    manifest={'purpose':'weld_roi_development_v1','phase':'development','samples':source['samples'],'settings':config,
        'source_preparation_sha256':prep.digest((args.prepared/'preparation_manifest.json').read_bytes()),
        'annotations_used_for_processing':False,'predictions_used_for_processing':False,'api_requests':0,
        'accuracy_evaluated':False,'crop_pixels_resized':False,'source_dimensions_preserved_in_full_views':True,
        'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'files':[{'relative_path':p.as_posix(),'sha256':prep.digest(b)} for p,b in files]}
    encoded=(json.dumps(manifest,indent=2)+'\n').encode();path=args.output/'preparation_manifest.json'
    if args.output.exists():
        if not path.is_file() or path.read_bytes()!=encoded:raise ValueError('Prepared ROI recipe differs; use a new versioned folder')
        for relative,data in files:
            if (args.output/relative).read_bytes()!=data:raise ValueError('Prepared ROI output changed')
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in files:
            target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_bytes(encoded)
    else:raise FileNotFoundError('Run --generate-only first')
    print('VERIFIED/PREPARED: 26 image-only ROI proposals, 78 photograph views and 104 maps. No resizing, annotation reads or API calls.',flush=True)
    return manifest,records


def review(args):
    manifest,regions=generate(args,False);sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    old_review=json.loads((args.prepared/'review/review_manifest.json').read_bytes())
    if old_review['processing_manifest_sha256']!=manifest['source_preparation_sha256']:raise ValueError('Source review differs')
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    folder=args.output/'review';folder.mkdir(exist_ok=True);rows=[];sections=[];annotation_hashes=[]
    for r in regions:
        sample=r['sample_id'];source=args.data/truth[sample]['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=truth[sample]['source_sha256']:raise ValueError('Source changed')
        original=prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        if not np.array_equal(original,cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)):raise ValueError('Native source differs')
        annotation=source.with_suffix('.json').read_bytes();expected=next(a['annotation_sha256'] for a in old_review['annotation_sources'] if a['sample_id']==sample)
        if prep.digest(annotation)!=expected:raise ValueError('Annotation changed')
        annotation_hashes.append({'sample_id':sample,'sha256':expected})
        marked=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR);automatic=marked.copy();present=set();h,w=original.shape
        rx1,ry1,rx2,ry2=r['roi_xyxy']
        cv2.rectangle(automatic,(rx1,ry1),(rx2-1,ry2-1),(0,180,220),1)
        for index,b in enumerate(json.loads(annotation)['shapes']):
            p=np.asarray(b['points'],float);label=b['label']
            if b.get('shape_type')!='rectangle' or label not in morphology.refinement.COLORS or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Invalid annotation')
            lo=p.min(0);hi=p.max(0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid box bounds')
            x1,y1=lo;x2,y2=hi;present.add(label)
            retained=max(0,min(x2,rx2)-max(x1,rx1))*max(0,min(y2,ry2)-max(y1,ry1))/((x2-x1)*(y2-y1))
            rows.append({'sample_id':sample,'box_index':index,'class':label,'retained_box_fraction':float(retained),
                'fully_retained':bool(retained>=1-1e-9),'at_least_95_percent_retained':bool(retained>=.95)})
            cv2.rectangle(marked,tuple(np.floor(lo).astype(int)),tuple(np.minimum([w-1,h-1],np.ceil(hi).astype(int))),morphology.refinement.COLORS[label],1)
        if any((truth[sample][k]=='1')!=(k in present) for k in morphology.refinement.COLORS):raise ValueError('Truth mismatch')
        (folder/f'{sample}.annotated.png').write_bytes(prep.encode(marked));(folder/f'{sample}.roi.png').write_bytes(prep.encode(automatic))
        panels=[('Manual labels: HUMAN ONLY',f'{sample}.annotated.png'),('Automatic ROI: human overlay',f'{sample}.roi.png'),
            ('Current full photograph',f'../variants/current/{sample}.png'),('Threshold: not defect segmentation',f'../maps/threshold/{sample}.png'),
            ('Largest closed component',f'../maps/selected_component/{sample}.png'),('ROI crop: no resized pixels',f'../variants/crop/{sample}.png'),
            ('Neutral background: constant gray 128',f'../variants/neutral_background/{sample}.png')]
        status='FULL-IMAGE FALLBACK' if r['fallback_full_image'] else ('FULL IMAGE' if r['removed_area_fraction']==0 else 'CROP')
        sections.append(f'<section id="{sample}"><h2>{sample}: {status}; removed area {r["removed_area_fraction"]:.1%}</h2><p>{html.escape(str(r["fallback_reasons"]))}</p><div class="grid">'+''.join(f'<figure><figcaption>{title}</figcaption><img src="{url}" alt="{title}"></figure>' for title,url in panels)+'</div></section>')
    byclass={}
    for k in morphology.refinement.COLORS:
        boxes=[r for r in rows if r['class']==k]
        byclass[k]={'boxes':len(boxes),'fully_retained':sum(r['fully_retained'] for r in boxes),
            'at_least_95_percent_retained':sum(r['at_least_95_percent_retained'] for r in boxes),
            'minimum_retained_fraction':min(r['retained_box_fraction'] for r in boxes)}
    audit={'development_images':len(regions),'nontrivial_crops':sum(r['removed_area_fraction']>0 for r in regions),
        'fallbacks':sum(r['fallback_full_image'] for r in regions),'mean_removed_area_fraction':float(np.mean([r['removed_area_fraction'] for r in regions])),
        'median_removed_area_fraction':float(np.median([r['removed_area_fraction'] for r in regions])),
        'per_class_rectangle_retention':byclass,
        'images_with_any_cut_box':sorted({r['sample_id'] for r in rows if not r['fully_retained']})}
    header='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Kaynak ROI incelemesi</title>
<style>body{font:16px system-ui;margin:24px;max-width:1800px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;background:#eee;overflow:auto}img{width:100%;image-rendering:pixelated}pre{white-space:pre-wrap}section{margin-top:30px}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>Otomatik kaynak bolgesi: kirpma guvenligi incelemesi</h1>
<p>26 gelistirme goruntusu; test ve referanslar haric. Yeni API istegi yok. ROI yalnizca ozgun fotograf piksellerinden uretilir: Gauss, ters Otsu esikleme, morfolojik kapanma ve en buyuk bagli bilesen. Boyut/merkez/alan kosullari saglanmazsa tam fotograf korunur. 3 piksel baglam eklenir.</p>
<p>Kutular uretimden sonra yalnizca denetim icin okunur. Bir kutu kesildiginde bunu raporlariz; ROI'yi gercek etiketle duzeltmeyiz. Kirpma kusurun tamamini tutmayabilir. Kutu koruma olcumu siniflandirma dogrulugu veya weld segmentation IoU degildir.</p>
<p>Kirpilan fotograf onceki islenmis fotografin ayni pikselleridir; CLAHE yeniden hesaplanmaz, buyutme yapilmaz. Neutral panel ROI disini sabit gri 128 yapar; yeni doku uretilmez. Tarayici panelleri farkli oranlarda buyutebilir; dosyalar ozgun piksel olcegindedir. Degisen kadraj LLM'nin kendi olceklemesini yine etkileyebilir.</p>'''
    nav=' | '.join(f'<a href="#{s}">{s}</a>' for s in manifest['samples'])
    (folder/'index.html').write_text(header+'<pre>'+html.escape(json.dumps(audit,indent=2))+'</pre>'+nav+''.join(sections)+'</html>',encoding='utf-8')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/'box_retention.csv').write_text(stream.getvalue(),encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'human_only':True,'api_requests':0,'accuracy_evaluated':False,
        'processing_manifest_sha256':sealed,'annotation_sources':annotation_hashes,**audit},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review changed generation')
    print(json.dumps(audit,indent=2));print(f'Human-only review: {folder/"index.html"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=ROOT/'outputs/morphological-detail-v2')
    p.add_argument('--config',type=Path,default=ROOT/'configs/weld_roi_v1.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/weld-roi-v1')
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
