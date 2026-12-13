"""Annotation-blind morphological detail enhancement; separate human review.

No API calls or test images. Black/white hats are NOT defect predictions.
"""
import argparse
import csv
import html
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import prepare_classical_refinement as refinement

ROOT=Path(__file__).resolve().parents[1]
prep=refinement.prep


def transform(baseline,config):
    if baseline.ndim!=2 or baseline.dtype!=np.uint8:raise ValueError('Expected grayscale uint8')
    if config['version']!='morphological-detail-v2' or config['kernel_shape']!='ellipse' or config['border']!='BORDER_REFLECT_101':raise ValueError('Unsupported recipe')
    gain=float(config['detail_gain'])
    if not 0<=gain<=1:raise ValueError('Detail gain must be between zero and one')
    variants={'current':baseline.copy()};maps={};stats=[]
    for size in config['kernel_sizes']:
        if not isinstance(size,int) or size<3 or size%2!=1:raise ValueError('Odd kernel >=3 required')
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        white=cv2.morphologyEx(baseline,cv2.MORPH_TOPHAT,kernel,borderType=cv2.BORDER_REFLECT_101)
        black=cv2.morphologyEx(baseline,cv2.MORPH_BLACKHAT,kernel,borderType=cv2.BORDER_REFLECT_101)
        maps[f'white_hat_{size}']=white;maps[f'black_hat_{size}']=black
        base=baseline.astype(np.float32)
        detail=gain*(white.astype(np.float32)-black.astype(np.float32))
        # Reduce the added contrast near available intensity limits. No labels.
        headroom=np.where(detail>=0,(255.0-base)/255.0,base/255.0)
        for prefix,floating in [('direct',base+detail),('bounded',base+detail*headroom)]:
            image=prep.to_uint8(floating);name=f'{prefix}_{size}'
            variants[name]=image
            stats.append({'variant':name,'mean_absolute_change_from_current':float(np.abs(image.astype(float)-baseline).mean()),
                'preclip_fraction':float(np.mean((floating<0)|(floating>255))),
                'new_extreme_fraction':float(np.mean(((image==0)|(image==255))&((baseline>0)&(baseline<255)))),
                'white_hat_mean':float(white.mean()),'black_hat_mean':float(black.mean())})
    return variants,maps,stats


def generate(args,write=False):
    config=json.loads(args.config.read_bytes());old_config=json.loads(args.baseline_config.read_bytes())
    files=[];images=[];stats=[];sources=[]
    for sample in refinement.SAMPLES:
        path=args.input/f'{sample}.png';raw=path.read_bytes();original=prep.load_image(path)
        old,_,_=refinement.transform(original,old_config)
        baseline=old['current']
        if prep.encode(baseline)!=(args.baseline/f'{sample}.png').read_bytes():raise ValueError('Existing baseline changed')
        variants,maps,measurements=transform(baseline,config)
        sources.append({'sample_id':sample,'source_sha256':prep.digest(raw)})
        for kind,group in [('variants',variants),('maps',maps)]:
            for name,image in group.items():
                if image.shape!=original.shape or image.dtype!=np.uint8:raise ValueError('Native dimensions/dtype changed')
                relative=Path(kind)/name/f'{sample}.png';data=prep.encode(image);files.append((relative,data))
                images.append({'sample_id':sample,'kind':kind,'name':name,'sha256':prep.digest(data),'relative_path':relative.as_posix()})
        stats.extend({'sample_id':sample,**m} for m in measurements)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    files.append((Path('processing_statistics.csv'),stream.getvalue().encode()))
    manifest={'purpose':'morphological_detail_development_v2','phase':'development','samples':list(refinement.SAMPLES),
        'settings':config,'baseline_settings':old_config,'sources':sources,'images':images,
        'annotations_used_for_processing':False,'api_requests':0,'accuracy_evaluated':False,
        'native_dimensions_preserved':True,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'files':[{'relative_path':p.as_posix(),'sha256':prep.digest(b)} for p,b in files]}
    encoded=(json.dumps(manifest,indent=2)+'\n').encode();path=args.output/'preparation_manifest.json'
    if args.output.exists():
        if not path.is_file() or path.read_bytes()!=encoded:raise ValueError('Prepared recipe differs; use a new versioned output folder')
        for relative,data in files:
            if (args.output/relative).read_bytes()!=data:raise ValueError('Prepared file changed')
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in files:
            target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_bytes(encoded)
    else:raise FileNotFoundError('Generate first with --generate-only')
    print(f'VERIFIED/PREPARED: {len(refinement.SAMPLES)} development images; 130 native photographs and 104 residual maps. Annotation-blind processing; no API calls.',flush=True)
    return manifest,stats


def review(args):
    manifest,stats=generate(args,False)
    sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    folder=args.output/'review';folder.mkdir(exist_ok=True);sections=[];annotations=[]
    for sample in refinement.SAMPLES:
        row=truth[sample];source=args.data/row['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=row['source_sha256']:raise ValueError('Source file changed')
        original=prep.load_image(args.input/f'{sample}.png')
        if not np.array_equal(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE),original):raise ValueError('Source pixels changed')
        annotation=source.with_suffix('.json').read_bytes();boxes=[];h,w=original.shape
        for shape in json.loads(annotation)['shapes']:
            p=np.asarray(shape['points'],float)
            if shape.get('shape_type')!='rectangle' or shape['label'] not in refinement.COLORS or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Unsupported annotation')
            lo=p.min(axis=0);hi=p.max(axis=0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid annotation; no correction applied')
            boxes.append((shape['label'],lo,hi))
        if any((row[k]=='1')!=any(b[0]==k for b in boxes) for k in refinement.COLORS):raise ValueError('Truth/annotation mismatch')
        marked=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR)
        for label,lo,hi in boxes:
            x1,y1=np.floor(lo).astype(int);x2,y2=np.ceil(hi).astype(int)
            cv2.rectangle(marked,(x1,y1),(min(w-1,x2),min(h-1,y2)),refinement.COLORS[label],1)
        (folder/f'{sample}.annotated.png').write_bytes(prep.encode(marked))
        (folder/f'{sample}.original.png').write_bytes(prep.encode(original))
        panels=[('Original',f'{sample}.original.png'),('Manual labels: HUMAN ONLY',f'{sample}.annotated.png'),
            ('Current baseline',f'../variants/current/{sample}.png')]
        for size in manifest['settings']['kernel_sizes']:
            panels.extend([(f'White top-hat {size}x{size}',f'../maps/white_hat_{size}/{sample}.png'),
                (f'Black-hat {size}x{size}',f'../maps/black_hat_{size}/{sample}.png'),
                (f'Direct addition ({size}x{size}): clipping diagnostic',f'../variants/direct_{size}/{sample}.png'),
                (f'Bounded addition ({size}x{size}): detail candidate',f'../variants/bounded_{size}/{sample}.png')])
        figures=''.join(f'<figure><figcaption>{html.escape(title)}</figcaption><img src="{url}" alt="{html.escape(title)}"></figure>' for title,url in panels)
        sections.append(f'<section id="{sample}"><h2>{sample} — native {w} × {h}</h2><div class="grid">{figures}</div></section>')
        annotations.append({'sample_id':sample,'annotation_sha256':prep.digest(annotation)})
    aggregate={}
    for name in ('direct_5','bounded_5','direct_9','bounded_9'):
        rows=[r for r in stats if r['variant']==name]
        aggregate[name]={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('sample_id','variant')}
    nav=' · '.join(f'<a href="#{s}">{s}</a>' for s in refinement.SAMPLES)
    page='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Morfolojik ayrıntı incelemesi</title>
<style>body{font:16px system-ui;margin:24px;max-width:1800px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;background:#eee;overflow:auto}img{width:100%;image-rendering:pixelated}figcaption{margin-bottom:8px}section{margin-top:32px}pre{white-space:pre-wrap}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>Black-hat / top-hat: çevrimdışı geliştirme incelemesi</h1>
<p>26 geliştirme görüntüsü; referanslar ve testler hariç. API isteği ve sınıflandırma yok. İlk iki panel özgün görüntü ve yalnızca insan için gerçek kutulardır. Diğer fotoğraflarda kutu yoktur.</p>
<p>White top-hat = I − açılma(I); black-hat = kapanma(I) − I. Haritalar aynı 0–255 ölçeğindedir; otomatik kontrast germe yapılmaz. Parlak tepki deposit, koyu tepki pore anlamına gelmez. Normal doku, çizikler, yansımalar ve kaynak kenarları da tepki verir.</p>
<p>5×5 ve 9×9 eliptik elemanlar küçük ayrıntılar için önceden seçildi; etiketlerden hesaplanmadı. Ek kazanç 0.5'tir. Direct paneller doğrudan eklemenin riskini gösterir. Bounded sürüm, pozitif değişimi (255−I)/255, negatif değişimi I/255 ile çarpar; uç tonlarda ek etkiyi azaltır. Bu azaltma yeni kırpmayı önler, sınıflandırma başarısını garanti etmez. Boyut piksel cinsindendir, fiziksel kusur boyutu değildir. Fotoğraflar özgün çözünürlüktedir; tarayıcıdaki büyütme yalnızca inceleme içindir.</p>
<ul><li>Kusurun şekli korunuyor mu, kenarında yapay hale oluşuyor mu?</li><li>Normal kaynak dokusu ve yansımalar da gereğinden fazla belirginleşiyor mu?</li><li>Koyu alanlar sıfıra, parlak alanlar 255'e yığılıyor mu?</li></ul>
<p>İstatistikler kalite veya doğruluk puanı değildir. İşlem üretimi etiketleri okumaz; insan incelemesi etiketleri yalnızca daha sonra okur.</p>'''
    (folder/'index.html').write_text(page+'<h2>Piksel değişimi ölçümleri</h2><pre>'+html.escape(json.dumps(aggregate,indent=2))+'</pre><nav>'+nav+'</nav>'+''.join(sections)+'</html>',encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'human_only':True,'phase':'development','api_requests':0,
        'accuracy_evaluated':False,'processing_manifest_sha256':sealed,'annotation_sources':annotations,
        'aggregate_processing_statistics':aggregate},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review changed prepared inputs')
    print(json.dumps(aggregate,indent=2));print(f'Human-only review: {folder / "index.html"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'outputs/development/images')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/classical-v2/variants/illumination_clahe')
    p.add_argument('--baseline-config',type=Path,default=ROOT/'configs/classical_refinement_v3.json')
    p.add_argument('--config',type=Path,default=ROOT/'configs/morphological_detail_v2.json')
    p.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/morphological-detail-v2')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate-only',action='store_true');mode.add_argument('--verify',action='store_true');mode.add_argument('--review',action='store_true')
    args=p.parse_args()
    if args.output.resolve() in {v.resolve() for v in (args.input,args.baseline,args.data)}:raise ValueError('Use separate outputs')
    if args.review:review(args)
    else:generate(args,args.generate_only)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
