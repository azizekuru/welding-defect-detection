"""Offline log-frequency illumination processing; no API calls or test images.

Fixed parameters, full native photographs, no annotation-dependent tuning.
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


def filter_image(original,c):
    if original.dtype!=np.uint8 or original.ndim!=2:raise ValueError('Expected uint8 grayscale')
    if c['version']!='homomorphic-v1':raise ValueError('Unexpected recipe')
    gl,gh,d0,transition=[float(c[k]) for k in ('gamma_low','gamma_high','cutoff_cycles_per_pixel','transition_c')]
    pad=c['reflect_padding']
    if not 0<gl<=gh<=1.5 or not 0<d0<.5 or transition<=0 or type(pad)!=int or pad<1:raise ValueError('Invalid frequency recipe')
    padded=np.pad(original.astype(np.float64),pad,mode='reflect')
    z=np.log1p(padded);mu=float(z.mean());h,w=z.shape
    fy=np.fft.fftfreq(h)[:,None];fx=np.fft.fftfreq(w)[None,:]
    lowpass=np.exp(-transition*(fy*fy+fx*fx)/(d0*d0))
    transfer=gl+(gh-gl)*(1-lowpass)
    spectrum=np.fft.fft2(z-mu)
    restored=np.fft.ifft2(spectrum*transfer).real+mu
    raw=np.expm1(restored)[pad:-pad,pad:-pad]
    if not np.isfinite(raw).all():raise ValueError('Nonfinite reconstruction')
    image=prep.to_uint8(raw)
    background=np.fft.ifft2(spectrum*lowpass).real+mu
    # Diagnostic displays only: linear background and log-domain correction.
    maps={'log_low_frequency_background':prep.to_uint8(np.expm1(background)[pad:-pad,pad:-pad]),
        'log_correction_display':prep.to_uint8(128+64*(restored-z)[pad:-pad,pad:-pad])}
    statistics={'preclip_fraction':float(np.mean((raw<0)|(raw>255))),
        'mean_absolute_change_from_original':float(np.abs(image.astype(float)-original).mean()),
        'new_extreme_fraction':float(np.mean(((image==0)|(image==255))&((original>0)&(original<255)))),
        'output_zero_fraction':float(np.mean(image==0)),'output_255_fraction':float(np.mean(image==255)),
        'maximum_imaginary_residual':float(np.abs(np.fft.ifft2(spectrum*transfer).imag).max())}
    return image,maps,statistics


def generate(args,write=False):
    c=json.loads(args.config.read_bytes());baseconfig=json.loads(args.baseline_config.read_bytes());files=[];rows=[];sources=[]
    for sample in refinement.SAMPLES:
        path=args.input/f'{sample}.png';raw=path.read_bytes();original=prep.load_image(path)
        old,_,_=refinement.transform(original,baseconfig);current=old['current']
        if prep.encode(current)!=(args.baseline/f'{sample}.png').read_bytes():raise ValueError('Current baseline differs')
        homo,maps,measurements=filter_image(original,c)
        enhanced=cv2.createCLAHE(clipLimit=c['clahe_clip'],tileGridSize=tuple(c['clahe_grid'])).apply(homo)
        variants={'original':original,'current':current,'homomorphic':homo,'homomorphic_clahe':enhanced}
        for kind,group in [('variants',variants),('maps',maps)]:
            for name,image in group.items():
                if image.shape!=original.shape or image.dtype!=np.uint8:raise ValueError('Native shape/dtype changed')
                files.append((Path(kind)/name/f'{sample}.png',prep.encode(image)))
        sources.append({'sample_id':sample,'sha256':prep.digest(raw)})
        rows.append({'sample_id':sample,**measurements,
            'clahe_new_extreme_fraction':float(np.mean(((enhanced==0)|(enhanced==255))&((original>0)&(original<255)))),
            'clahe_mean_absolute_change':float(np.abs(enhanced.astype(float)-original).mean())})
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    files.append((Path('processing_statistics.csv'),stream.getvalue().encode()))
    manifest={'purpose':'homomorphic_development_v1','phase':'development','settings':c,'baseline_settings':baseconfig,
        'samples':list(refinement.SAMPLES),'sources':sources,'annotations_used_for_processing':False,'api_requests':0,
        'accuracy_evaluated':False,'native_dimensions_preserved':True,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'files':[{'relative_path':p.as_posix(),'sha256':prep.digest(b)} for p,b in files]}
    encoded=(json.dumps(manifest,indent=2)+'\n').encode();path=args.output/'preparation_manifest.json'
    if args.output.exists():
        if not path.is_file() or path.read_bytes()!=encoded:raise ValueError('Prepared recipe differs; use a new output version')
        for relative,data in files:
            if (args.output/relative).read_bytes()!=data:raise ValueError('Prepared output changed')
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in files:
            target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_bytes(encoded)
    else:raise FileNotFoundError('Run --generate-only first')
    print('VERIFIED/PREPARED: 26 development photographs x 4 conditions = 104 native PNGs; 52 diagnostic maps. No annotations read or API calls.',flush=True)
    return manifest,rows


def review(args):
    manifest,rows=generate(args,False);sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    folder=args.output/'review';folder.mkdir(exist_ok=True);sections=[];annotations=[]
    for sample in refinement.SAMPLES:
        source=args.data/truth[sample]['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=truth[sample]['source_sha256']:raise ValueError('Source changed')
        original=prep.load_image(args.input/f'{sample}.png')
        if not np.array_equal(original,cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)):raise ValueError('Source pixels changed')
        annotation=source.with_suffix('.json').read_bytes();marked=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR);h,w=original.shape;present=set()
        for b in json.loads(annotation)['shapes']:
            p=np.asarray(b['points'],float);label=b['label']
            if b.get('shape_type')!='rectangle' or label not in refinement.COLORS or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Invalid annotation')
            lo=p.min(0);hi=p.max(0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid rectangle')
            present.add(label);cv2.rectangle(marked,tuple(np.floor(lo).astype(int)),tuple(np.minimum([w-1,h-1],np.ceil(hi).astype(int))),refinement.COLORS[label],1)
        if any((truth[sample][k]=='1')!=(k in present) for k in refinement.COLORS):raise ValueError('Truth mismatch')
        annotations.append({'sample_id':sample,'sha256':prep.digest(annotation)})
        (folder/f'{sample}.annotated.png').write_bytes(prep.encode(marked))
        panels=[('Original',f'../variants/original/{sample}.png'),('Manual labels: HUMAN ONLY',f'{sample}.annotated.png'),
            ('Current: subtraction + CLAHE 2.0',f'../variants/current/{sample}.png'),
            ('Homomorphic: mean-log restored',f'../variants/homomorphic/{sample}.png'),
            ('Homomorphic + same CLAHE 2.0',f'../variants/homomorphic_clahe/{sample}.png'),
            ('Low-frequency log-background estimate',f'../maps/log_low_frequency_background/{sample}.png')]
        sections.append(f'<section id="{sample}"><h2>{sample}</h2><div class="grid">'+''.join(f'<figure><figcaption>{title}</figcaption><img src="{url}" alt="{title}"></figure>' for title,url in panels)+'</div></section>')
    aggregate={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='sample_id'}
    header='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Homomorfik filtre incelemesi</title>
<style>body{font:16px system-ui;margin:24px;max-width:1800px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;background:#eee;overflow:auto}img{width:100%;image-rendering:pixelated}pre{white-space:pre-wrap}section{margin-top:30px}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>Logaritma + Fourier ile aydinlatma duzeltme</h1>
<p>26 gelistirme goruntusu; testler ve referanslar haric. API istegi ve siniflandirma yok. Sabit parametreler etiketlerden hesaplanmadi. Tum fotograflar ozgun boyutta; kirpma, buyutme veya yeni ayrinti uretimi yok.</p>
<p>log(1+I), ortalama log degerini cikarma, FFT, frekans filtresi, ters FFT ve ortalamayi geri ekleme, exp(z)-1. 32 piksel yansitmali dolgu, periyodik kenar etkisini azaltmak icin kullanilir; sonra ayni boyuta geri donulur. Ayni log ortalamasini korumak ayni aritmetik parlaklik ortalamasi demek degildir.</p>
<p>Dusuk frekans kazanci 0.75, yuksek frekans kazanci 1.0: yuksek frekanslara ek kazanc verilmez. Bu gurultunun goreli olarak belirginlesmeyecegini garanti etmez. Kesim 0.025 dongu/piksel, gecis c=1. Homomorfik + CLAHE panelinde mevcut yontemle ayni CLAHE 2.0 / 4x2 izgara kullanilir.</p>
<ul><li>Isik farki azalirken pore/deposit sekli ve stain ayrimi korunuyor mu?</li><li>Normal doku daha fazla kusur gibi gorunuyor mu?</li><li>Parlak yansimalar beyaza veya koyu alanlar siyaha yigiliyor mu?</li></ul>
<p>Olcumler kalite veya siniflandirma puani degildir. Kutular yalnizca ikinci insan panelinde. Arka plan tahmini fiziksel olarak saf aydinlatma oldugu kanitlanmis bir goruntu degildir. Tarayici buyutmesi dosyalari degistirmez.</p>'''
    nav=' | '.join(f'<a href="#{s}">{s}</a>' for s in refinement.SAMPLES)
    (folder/'index.html').write_text(header+'<pre>'+html.escape(json.dumps(aggregate,indent=2))+'</pre>'+nav+''.join(sections)+'</html>',encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'human_only':True,'api_requests':0,'accuracy_evaluated':False,
        'processing_manifest_sha256':sealed,'annotation_sources':annotations,'aggregate':aggregate},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review changed processing')
    print(json.dumps(aggregate,indent=2));print(f'Human-only review: {folder/"index.html"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'outputs/development/images')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/classical-v2/variants/illumination_clahe')
    p.add_argument('--baseline-config',type=Path,default=ROOT/'configs/classical_refinement_v3.json')
    p.add_argument('--config',type=Path,default=ROOT/'configs/homomorphic_v1.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/homomorphic-v1')
    p.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--generate-only',action='store_true');mode.add_argument('--verify',action='store_true');mode.add_argument('--review',action='store_true')
    args=p.parse_args()
    if args.output.resolve() in {x.resolve() for x in (args.input,args.baseline,args.data)}:raise ValueError('Use separate outputs')
    if args.review:review(args)
    else:generate(args,args.generate_only)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
