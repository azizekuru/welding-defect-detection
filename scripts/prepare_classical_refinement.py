"""Controlled classical-processing refinement and separate HUMAN-ONLY review.

Generation reads images/settings only. --review verifies generated inputs before
reading manual annotations. No API calls, model changes, predictions or test data.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import prepare_classical_v2 as prep
from run_fewshot_check import REFERENCES

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=tuple(s for s in prep.SAMPLES if s not in REFERENCES)
NAMES=('original','current','half_correction','half_soft_clahe','bilateral_half_soft')
COLORS={'pore':(30,70,220),'deposit':(0,170,190),'discontinuity':(210,130,0),'stain':(180,50,170)}


def transform(original,c):
    if original.ndim!=2 or original.dtype!=np.uint8:raise ValueError('Expected native grayscale uint8')
    variants={};statistics=[];background=None
    for v in c['variants']:
        name=v['name']
        if name=='original':image=original.copy();preclip=0.0
        else:
            base=original
            if v['bilateral']:
                b=c['bilateral'];base=cv2.bilateralFilter(original,b['diameter'],b['sigma_color'],b['sigma_space'],borderType=cv2.BORDER_REFLECT_101)
            b=c['illumination'];sigma=max(b['minimum_sigma'],original.shape[0]*b['sigma_height_fraction'])
            estimate=cv2.GaussianBlur(base.astype(np.float32),(0,0),sigma,borderType=cv2.BORDER_REFLECT_101)
            corrected=base.astype(np.float32)-v['gain']*estimate+v['gain']*b['offset']
            preclip=float(np.mean((corrected<0)|(corrected>255)))
            image=cv2.createCLAHE(clipLimit=v['clip_limit'],tileGridSize=tuple(c['tile_grid'])).apply(prep.to_uint8(corrected))
            if name=='current':background=prep.to_uint8(estimate)
        variants[name]=image
        difference=image.astype(np.float32)-original
        statistics.append({'variant':name,'preclip_fraction':preclip,'mean_intensity':float(image.mean()),
            'mean_absolute_change':float(np.abs(difference).mean()),'output_zero_fraction':float(np.mean(image==0)),
            'output_255_fraction':float(np.mean(image==255)),
            'changed_pixel_fraction':float(np.mean(image!=original))})
    diagnostics={'estimated_background':background,
        'current_absolute_change':cv2.absdiff(variants['current'],original),
        'bilateral_half_absolute_change':cv2.absdiff(variants['bilateral_half_soft'],original)}
    return variants,diagnostics,statistics


def generate(args,write=False):
    c=json.loads(args.config.read_bytes())
    if c['version']!='classical-refinement-v3' or tuple(v['name'] for v in c['variants'])!=NAMES:raise ValueError('Unexpected recipe')
    exports=[];records=[];stats=[]
    for sample in SAMPLES:
        path=args.input/f'{sample}.png';original=prep.load_image(path)
        variants,diagnostics,measurements=transform(original,c)
        for name,image in variants.items():
            if image.shape!=original.shape or image.dtype!=np.uint8:raise ValueError('Native dimensions or dtype changed')
            data=prep.encode(image)
            if name=='original' and data!=path.read_bytes():raise ValueError('Original export differs')
            if name=='current' and data!=(args.baseline/f'{sample}.png').read_bytes():raise ValueError('Current recipe no longer reproduces the existing baseline')
            relative=Path('variants')/name/f'{sample}.png';exports.append((relative,data))
            records.append({'sample_id':sample,'variant':name,'sha256':prep.digest(data),
                'source_sha256':prep.digest(path.read_bytes()),'relative_path':relative.as_posix(),
                'width':original.shape[1],'height':original.shape[0]})
        for name,image in diagnostics.items():exports.append((Path('diagnostics')/name/f'{sample}.png',prep.encode(image)))
        stats.extend({'sample_id':sample,**m} for m in measurements)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    exports.append((Path('processing_statistics.csv'),stream.getvalue().encode()))
    manifest={'purpose':'controlled_classical_refinement_development','phase':'development','settings':c,
        'samples':list(SAMPLES),'images':records,'annotations_used_for_processing':False,'api_requests':0,
        'native_dimensions_preserved':True,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'statistics_are_quality_scores':False,
        'files':[{'relative_path':p.as_posix(),'sha256':prep.digest(data)} for p,data in exports]}
    manifest_bytes=(json.dumps(manifest,indent=2)+'\n').encode();manifest_path=args.output/'preparation_manifest.json'
    if args.output.exists():
        if not manifest_path.is_file() or manifest_path.read_bytes()!=manifest_bytes:raise ValueError('Existing preparation differs; create a new versioned folder')
        for relative,data in exports:
            if (args.output/relative).read_bytes()!=data:raise ValueError('Prepared image/statistics changed')
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in exports:
            path=args.output/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        manifest_path.write_bytes(manifest_bytes)
    else:raise FileNotFoundError('Generate inputs first')
    print('VERIFIED/PREPARED: 26 development images x 5 conditions = 130 native photographs; 78 diagnostic maps. Annotation-blind processing, no API calls.',flush=True)
    return manifest,stats


def human_sheet(sample,variants,boxes):
    original=variants['original'];h,w=original.shape
    panels=[('Original',original),('Original + manual annotations (human only)',original),
            ('Current: correction 1.0 + CLAHE 2.0',variants['current']),
            ('Correction 0.5 + CLAHE 2.0',variants['half_correction']),
            ('Correction 0.5 + CLAHE 1.0',variants['half_soft_clahe']),
            ('Bilateral + correction 0.5 + CLAHE 1.0',variants['bilateral_half_soft'])]
    canvas=np.full((720,1400,3),247,np.uint8)
    cv2.putText(canvas,f'{sample}: native {w}x{h} px | HUMAN REVIEW ONLY',(20,28),0,.65,(25,25,100),1,cv2.LINE_AA)
    for i,(title,image) in enumerate(panels):
        left=20+i%2*690;top=65+i//2*205
        cv2.putText(canvas,title,(left,top),0,.50,(25,25,25),1,cv2.LINE_AA)
        factor=min(4,650//w,165//h)
        if factor<1:raise ValueError('Image exceeds review canvas')
        shown=cv2.cvtColor(cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        if i==1:
            for b in boxes:
                x1,y1,x2,y2=b['box'];cv2.rectangle(shown,(int(x1*factor),int(y1*factor)),
                    (min(w*factor-1,int(x2*factor)),min(h*factor-1,int(y2*factor))),COLORS[b['label']],1)
        canvas[top+15:top+15+shown.shape[0],left:left+shown.shape[1]]=shown
    for i,(name,color) in enumerate(COLORS.items()):
        cv2.rectangle(canvas,(20+i*330,675),(38+i*330,693),color,-1)
        cv2.putText(canvas,name,(47+i*330,691),0,.55,(25,25,25),1,cv2.LINE_AA)
    return prep.encode(canvas)


def review(args):
    manifest,stats=generate(args,False)
    sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    rows=[];annotation_hashes=[];contrast=[]
    folder=args.output/'review';folder.mkdir(exist_ok=True)
    for sample in SAMPLES:
        source=args.data/truth[sample]['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=truth[sample]['source_sha256']:raise ValueError('Source changed')
        original=prep.load_image(args.input/f'{sample}.png')
        decoded=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(decoded,original):raise ValueError('Original pixels differ from source')
        annotation_raw=source.with_suffix('.json').read_bytes();annotation=json.loads(annotation_raw);boxes=[];h,w=original.shape
        for shape in annotation['shapes']:
            p=np.asarray(shape['points'],float)
            if shape.get('shape_type')!='rectangle' or shape['label'] not in COLORS or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Unsupported annotation')
            lo=p.min(axis=0);hi=p.max(axis=0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid box; no automatic correction')
            boxes.append({'label':shape['label'],'box':[*lo.tolist(),*hi.tolist()]})
        if any((truth[sample][k]=='1')!=any(b['label']==k for b in boxes) for k in COLORS):raise ValueError('CSV/annotation mismatch')
        variants={name:prep.load_image(args.output/'variants'/name/f'{sample}.png') for name in NAMES}
        (folder/f'{sample}.png').write_bytes(human_sheet(sample,variants,boxes))
        union=np.zeros(original.shape,bool)
        for b in boxes:
            x1,y1,x2,y2=b['box'];union[math.floor(y1):math.ceil(y2),math.floor(x1):math.ceil(x2)]=True
        # Human diagnostic only: rectangle/background contrast is not segmentation truth.
        for i,b in enumerate(boxes):
            x1,y1,x2,y2=b['box'];x1,y1,x2,y2=math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)
            context=np.zeros(original.shape,bool);context[max(0,y1-3):min(h,y2+3),max(0,x1-3):min(w,x2+3)]=True
            context&=~union
            for name,image in variants.items():
                value=float(image[y1:y2,x1:x2].mean()-image[context].mean()) if context.any() else None
                contrast.append({'sample_id':sample,'box_index':i,'class':b['label'],'variant':name,
                    'box_mean_minus_unannotated_context_mean':value,'context_pixels':int(context.sum())})
        annotation_hashes.append({'sample_id':sample,'annotation_sha256':prep.digest(annotation_raw)})
        rows.append(f'<h2 id="{sample}">{sample}</h2><img src="{sample}.png" alt="Human-only comparison">')
    header=('<!doctype html><html lang="tr"><meta charset="utf-8"><title>Klasik işleme karşılaştırması</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:16px}img{max-width:100%}li{margin:8px 0}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:8px}</style>'
        '<h1>Klasik görüntü işleme: kontrollü parametre incelemesi</h1>'
        '<p>26 geliştirme görüntüsü. API isteği ve sınıflandırma yapılmadı. Renkli gerçek etiketler yalnızca insan incelemesi için ikinci paneldedir.</p>'
        '<ul><li>Birinci paneldeki küçük kusurun şekli sonraki panellerde korunuyor mu?</li>'
        '<li>Leke veya normal parlama, işleme sonrasında delik/birikinti gibi görünmeye başlıyor mu?</li>'
        '<li>Arka plan düzeltmesi yarıya indirildiğinde hangi ayrıntılar kayboluyor veya daha doğal kalıyor?</li>'
        '<li>CLAHE sınırı azaltıldığında ve bilateral eklendiğinde küçük kusurlar siliniyor mu?</li></ul>'
        '<p>İstatistikler kalite veya doğruluk puanı değildir. Daha yüksek kontrast, daha iyi kusur ayrımı anlamına gelmez. '
        'Kutular piksel maskesi değildir; çevrede etiketsiz piksel bulunması onun fiziksel olarak normal olduğunu kanıtlamaz.</p>')
    table='<table><tr><th>Koşul</th><th>Ortalama mutlak piksel değişimi</th><th>İlk kırpma oranı</th></tr>'
    aggregate={}
    for name in NAMES:
        values=[r for r in stats if r['variant']==name]
        aggregate[name]={k:float(np.mean([r[k] for r in values])) for k in ('mean_absolute_change','preclip_fraction','output_zero_fraction','output_255_fraction')}
        table+=f'<tr><td>{name}</td><td>{aggregate[name]["mean_absolute_change"]:.2f}</td><td>{aggregate[name]["preclip_fraction"]:.2%}</td></tr>'
    nav='<p>'+ ' · '.join(f'<a href="#{s}">{s}</a>' for s in SAMPLES)+'</p>'
    (folder/'index.html').write_text(header+table+'</table>'+nav+''.join(rows)+'</html>',encoding='utf-8')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(contrast[0]));writer.writeheader();writer.writerows(contrast)
    (folder/'rectangle_contrast.csv').write_text(stream.getvalue(),encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'phase':'development','human_only':True,'api_requests':0,
        'processing_manifest_sha256':sealed,'annotation_sources':annotation_hashes,'aggregate_processing_statistics':aggregate,
        'quality_or_accuracy_evaluated':False},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review modified processing inputs')
    print(json.dumps(aggregate,indent=2));print(f'Human-only review: {(folder/"index.html").resolve()}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'outputs/development/images')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/classical-v2/variants/illumination_clahe')
    p.add_argument('--config',type=Path,default=ROOT/'configs/classical_refinement_v3.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/classical-refinement-v3')
    p.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--generate-only',action='store_true');mode.add_argument('--review',action='store_true');mode.add_argument('--verify',action='store_true')
    args=p.parse_args()
    try:
        if args.output.resolve() in {v.resolve() for v in (args.input,args.baseline,args.data)}:raise ValueError('Use separate generated outputs')
        if args.generate_only:generate(args,True)
        elif args.review:review(args)
        else:generate(args,False)
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
