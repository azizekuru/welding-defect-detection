"""Offline local morphology support and separate human error audit. No API calls.

A fixed image-only gate restricts existing bounded_5 contrast enhancement.
Labels/predictions are read only AFTER generation and verification.
"""
import argparse
import contextlib
import csv
import html
import io
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import prepare_morphological_detail as morphology
import run_gemini_pilot as api
import evaluate_pilot as evaluator

ROOT=Path(__file__).resolve().parents[1]
prep=morphology.prep


def transform(current,bounded,black,config,white=None):
    if any(x.dtype!=np.uint8 or x.ndim!=2 or x.shape!=current.shape for x in (current,bounded,black)):raise ValueError('Expected matching native uint8 images')
    if config['version']!='selective-morphology-v2':raise ValueError('Unexpected recipe')
    if white is None or white.shape!=current.shape or white.dtype!=np.uint8:raise ValueError('Matching white-hat required')
    core=np.zeros_like(current);threshold=np.zeros_like(current);components=[];h,w=current.shape
    for polarity,response in [('dark',black),('bright',white)]:
        binary=np.where(response>=config['response_threshold'],255,0).astype(np.uint8)
        threshold=np.maximum(threshold,binary)
        n,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8,ltype=cv2.CV_32S)
        for i in range(1,n):
            x,y,bw,bh,area=map(int,stats[i]);aspect=max(bw,bh)/min(bw,bh);fill=area/(bw*bh);reasons=[]
            if not config['minimum_component_area']<=area<=config['maximum_component_area']:reasons.append('area')
            if max(bw,bh)>config['maximum_box_side']:reasons.append('box_size')
            if aspect>config['maximum_aspect_ratio']:reasons.append('elongation')
            if fill<config['minimum_box_fill']:reasons.append('box_fill')
            m=config['border_margin']
            if x<m or y<m or x+bw>w-m or y+bh>h-m:reasons.append('image_border')
            accepted=not reasons
            if accepted:core[labels==i]=255
            components.append({'polarity':polarity,'component_id':i,'x':x,'y':y,'width':bw,'height':bh,'area':area,
                'aspect_ratio':aspect,'box_fill':fill,'accepted':accepted,'rejection_reasons':reasons})
    k=config['context_dilation_size'];kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    support=cv2.dilate(core,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    k=config['feather_kernel_size']
    weight=cv2.GaussianBlur(support.astype(np.float32)/255,(k,k),config['feather_sigma'],borderType=cv2.BORDER_REFLECT_101)
    weight[support==0]=0
    floating=current.astype(np.float32)+weight*(bounded.astype(np.float32)-current.astype(np.float32))
    selective=prep.to_uint8(floating)
    if not np.array_equal(selective[support==0],current[support==0]):raise ValueError('Changed pixels outside the selected support')
    maps={'black_hat_5':black,'white_hat_5':white,'threshold':threshold,'accepted_core':core,'weight':prep.to_uint8(255*weight)}
    summary={'accepted_components':sum(c['accepted'] for c in components),'all_components':len(components),
        'core_pixel_fraction':float(np.mean(core>0)),'support_pixel_fraction':float(np.mean(support>0)),
        'changed_pixel_fraction':float(np.mean(selective!=current)),
        'mean_absolute_change':float(np.abs(selective.astype(float)-current).mean()),
        'preclip_fraction':float(np.mean((floating<0)|(floating>255))),
        'new_extreme_fraction':float(np.mean(((selective==0)|(selective==255))&((current>0)&(current<255))))}
    return selective,maps,components,summary


def generate(args,write=False):
    old=argparse.Namespace(input=ROOT/'outputs/development/images',baseline=ROOT/'outputs/classical-v2/variants/illumination_clahe',
        baseline_config=ROOT/'configs/classical_refinement_v3.json',config=ROOT/'configs/morphological_detail_v2.json',output=args.prepared)
    with contextlib.redirect_stdout(io.StringIO()):old_manifest,_=morphology.generate(old,False)
    config=json.loads(args.config.read_bytes());files=[];summaries=[];records=[]
    for sample in old_manifest['samples']:
        current=prep.load_image(args.prepared/'variants/current'/f'{sample}.png')
        bounded=prep.load_image(args.prepared/'variants/bounded_5'/f'{sample}.png')
        black=prep.load_image(args.prepared/'maps/black_hat_5'/f'{sample}.png')
        white=prep.load_image(args.prepared/'maps/white_hat_5'/f'{sample}.png')
        selective,maps,components,summary=transform(current,bounded,black,config,white)
        summaries.append({'sample_id':sample,**summary})
        for kind,group in [('variants',{'current':current,'bounded_5':bounded,'selective_5':selective}),('maps',maps)]:
            for name,image in group.items():
                data=prep.encode(image);relative=Path(kind)/name/f'{sample}.png';files.append((relative,data))
                records.append({'sample_id':sample,'kind':kind,'name':name,'relative_path':relative.as_posix(),'sha256':prep.digest(data)})
        files.append((Path('components')/f'{sample}.json',(json.dumps(components,indent=2)+'\n').encode()))
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    files.append((Path('processing_statistics.csv'),stream.getvalue().encode()))
    manifest={'purpose':'selective_morphology_development_v2','phase':'development','settings':config,
        'source_preparation_sha256':prep.digest((args.prepared/'preparation_manifest.json').read_bytes()),
        'samples':old_manifest['samples'],'annotations_used_for_processing':False,'predictions_used_for_processing':False,
        'api_requests':0,'accuracy_evaluated':False,'images':records,'native_dimensions_preserved':True,
        'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'files':[{'relative_path':p.as_posix(),'sha256':prep.digest(b)} for p,b in files]}
    encoded=(json.dumps(manifest,indent=2)+'\n').encode();path=args.output/'preparation_manifest.json'
    if args.output.exists():
        if not path.is_file() or path.read_bytes()!=encoded:raise ValueError('Prepared recipe differs; use a new versioned folder')
        for relative,data in files:
            if (args.output/relative).read_bytes()!=data:raise ValueError('Prepared file changed')
    elif write:
        args.output.mkdir(parents=True)
        for relative,data in files:
            target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_bytes(encoded)
    else:raise FileNotFoundError('Generate first')
    print('VERIFIED/PREPARED: 26 development images, 78 native photographs and 130 maps. Image-only support; no API calls.',flush=True)
    return manifest,summaries


def review(args):
    manifest,summaries=generate(args,False);sealed=prep.digest((args.output/'preparation_manifest.json').read_bytes())
    with args.truth.open(encoding='utf-8',newline='') as f:truth={r['sample_id']:r for r in csv.DictReader(f)}
    old_review=json.loads((args.prepared/'review/review_manifest.json').read_bytes())
    if old_review['processing_manifest_sha256']!=manifest['source_preparation_sha256']:raise ValueError('Old review does not match processing')
    folder=args.output/'review';folder.mkdir(exist_ok=True);sections=[];audit=[];annotation_hashes=[]
    for sample in manifest['samples']:
        source=args.data/truth[sample]['source_image'];raw=source.read_bytes()
        if prep.digest(raw)!=truth[sample]['source_sha256']:raise ValueError('Source changed')
        original=prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        if not np.array_equal(original,cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)):raise ValueError('Source pixels changed')
        annotation_raw=source.with_suffix('.json').read_bytes()
        expected=next(r['annotation_sha256'] for r in old_review['annotation_sources'] if r['sample_id']==sample)
        if prep.digest(annotation_raw)!=expected:raise ValueError('Annotation changed')
        marked=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR);weight=prep.load_image(args.output/'maps/weight'/f'{sample}.png')
        h,w=original.shape;present=set()
        for index,b in enumerate(json.loads(annotation_raw)['shapes']):
            p=np.asarray(b['points'],float);label=b['label']
            if b.get('shape_type')!='rectangle' or label not in morphology.refinement.COLORS or p.shape!=(2,2) or not np.isfinite(p).all():raise ValueError('Invalid annotation')
            lo=p.min(axis=0);hi=p.max(axis=0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Invalid bounds')
            x1,y1=np.floor(lo).astype(int);x2,y2=np.ceil(hi).astype(int);present.add(label)
            cv2.rectangle(marked,(x1,y1),(min(w-1,x2),min(h-1,y2)),morphology.refinement.COLORS[label],1)
            audit.append({'sample_id':sample,'box_index':index,'class':label,
                'box_pixel_count':(x2-x1)*(y2-y1),'box_fraction_with_weight':float(np.mean(weight[y1:y2,x1:x2]>0)),
                'box_mean_weight':float(weight[y1:y2,x1:x2].mean()/255)})
        if any((truth[sample][k]=='1')!=(k in present) for k in api.CLASSES):raise ValueError('Truth mismatch')
        annotation_hashes.append({'sample_id':sample,'sha256':expected})
        (folder/f'{sample}.annotated.png').write_bytes(prep.encode(marked))
        panels=[('Original + manual labels: HUMAN ONLY',f'{sample}.annotated.png'),('Current baseline',f'../variants/current/{sample}.png'),
            ('Full bounded_5',f'../variants/bounded_5/{sample}.png'),('Black-hat response: NOT defects',f'../maps/black_hat_5/{sample}.png'),
            ('White top-hat response: NOT defects',f'../maps/white_hat_5/{sample}.png'),
            ('Accepted small compact components: NOT defects',f'../maps/accepted_core/{sample}.png'),
            ('Local enhancement weight',f'../maps/weight/{sample}.png'),('Selective photograph',f'../variants/selective_5/{sample}.png')]
        sections.append(f'<section id="{sample}"><h2>{sample}</h2><div class="grid">'+''.join(f'<figure><figcaption>{html.escape(title)}</figcaption><img src="{url}" alt="{html.escape(title)}"></figure>' for title,url in panels)+'</div></section>')
    # Saved LLM decisions are read only here, after generation is sealed.
    config=json.loads((args.run/'run_config.json').read_bytes())
    if config['purpose']!='morphological_paired_repeat_development_v1' or len(config['images'])!=48:raise ValueError('Expected complete paired morphology run')
    if api.digest(args.truth.read_bytes())!=config['private_manifest_sha256']:raise ValueError('Run truth differs')
    summary,_=evaluator.evaluate(args.run,args.truth);errors=[]
    for task in config['images']:
        r=json.loads((args.run/f'{task["sample_id"]}.{task["variant"]}.json').read_bytes())
        api.validate_record(r,task,config['model_requested'])
        expected=prep.digest((args.prepared/'variants'/task['condition']/f'{task["sample_id"]}.png').read_bytes())
        if task['primary_photo_sha256']!=expected:raise ValueError('Prediction input differs from reviewed photo')
        for k in api.CLASSES:
            actual=truth[task['sample_id']][k]=='1';pred=r['prediction'][k]
            errors.append({'sample_id':task['sample_id'],'condition':task['condition'],'repeat':task['repeat'],'class':k,
                'actual':int(actual),'predicted':int(pred),'outcome':('TP' if actual else 'FP') if pred else ('FN' if actual else 'TN')})
    focus=[]
    for s in sorted({r['sample_id'] for r in errors}):
        entries={}
        for c in ('current','bounded_5'):
            entries[c]=' / '.join(next(r['outcome'] for r in errors if r['sample_id']==s and r['condition']==c and r['repeat']==rep and r['class']=='pore') for rep in (1,2))
        focus.append(f'<tr><td><a href="#{s}">{s}</a></td><td>{entries["current"]}</td><td>{entries["bounded_5"]}</td></tr>')
    coverage={}
    for k in ('pore','deposit'):
        rows=[r for r in audit if r['class']==k]
        coverage[k]={'boxes':len(rows),'boxes_with_any_support':sum(r['box_fraction_with_weight']>0 for r in rows),
            'boxes_with_at_least_half_support':sum(r['box_fraction_with_weight']>=.5 for r in rows)}
    aggregate={k:float(np.mean([r[k] for r in summaries])) for k in summaries[0] if k!='sample_id'}
    note='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Se\xe7ici morfoloji incelemesi</title>
<style>body{font:16px system-ui;margin:24px;max-width:1800px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;background:#eee;overflow:auto}img{width:100%;image-rendering:pixelated}pre{white-space:pre-wrap}section{margin-top:30px}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>K\xfc\xe7\xfck ve kompakt b\xf6lgelerde se\xe7ici morfolojik etki</h1>
<p>26 geli\u015ftirme g\xf6r\xfcnt\xfcs\xfc; testler ve referanslar hari\xe7. Yeni API iste\u011fi yok. \xdcretim s\u0131ras\u0131nda etiket veya LLM karar\u0131 okunmaz. E\u015fik ve \u015fekil s\u0131n\u0131rlar\u0131 \xf6nceden sabittir; bu s\u0131n\u0131rlar\u0131 ge\xe7en normal doku da se\xe7ilebilir, ger\xe7ek g\xf6zenekler elenebilir.</p>
<p>Black-hat veya white top-hat >=20; iki tepki ayri ayri incelenir; bile\u015fen alan\u0131 2\u201340 piksel; en uzun kutu kenar\u0131 \u226412; en/boy oran\u0131 \u22642.5; kutu dolulu\u011fu \u22650.35; g\xf6r\xfcnt\xfc s\u0131n\u0131r\u0131ndan 2 piksel uzakl\u0131k. Eliptik 3\xd73 geni\u015fletme ve 3\xd73 Gauss yumu\u015fatma ile etki alan\u0131 olu\u015fturulur. Bu alan\u0131n d\u0131\u015f\u0131nda foto\u011fraf mevcut y\xf6ntemle ayn\u0131d\u0131r. Alan i\xe7inde yaln\u0131zca \xf6nceki bounded_5 fark\u0131 uygulan\u0131r. Bu bir kusur s\u0131n\u0131fland\u0131r\u0131c\u0131s\u0131 de\u011fildir.</p>
<p>Kutu kapsam\u0131, manuel dikd\xf6rtgen i\xe7indeki etki alan\u0131n\u0131 g\xf6sterir; piksel d\xfczeyinde kusur ger\xe7e\u011fi veya detection accuracy de\u011fildir. Ger\xe7ek kutunun d\u0131\u015f\u0131ndaki se\xe7ili pikselleri otomatik yanl\u0131\u015f alarm kabul etmiyoruz. Yeni se\xe7ici foto\u011fraf i\xe7in hen\xfcz s\u0131n\u0131fland\u0131rma yap\u0131lmad\u0131.</p>
<h2>\xd6nceki LLM deneyi: pore kararlar\u0131</h2><p>Her h\xfccre tekrar 1 / tekrar 2. TP: yakalanan kusur; FN: ka\xe7\u0131r\u0131lan kusur; FP: yanl\u0131\u015f alarm; TN: do\u011fru negatif.</p>'''
    nav=' \xb7 '.join(f'<a href="#{s}">{s}</a>' for s in manifest['samples'])
    (folder/'index.html').write_text(note+'<table><tr><th>G\xf6r\xfcnt\xfc</th><th>Current</th><th>Bounded_5</th></tr>'+''.join(focus)+'</table><h2>Yeni i\u015flemin \xe7evrimd\u0131\u015f\u0131 \xf6l\xe7\xfcmleri</h2><pre>'+html.escape(json.dumps({'processing':aggregate,'rectangle_support_diagnostic':coverage},indent=2))+'</pre>'+nav+''.join(sections)+'</html>',encoding='utf-8')
    for name,rows in [('rectangle_support.csv',audit),('historical_class_decisions.csv',errors)]:
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (folder/name).write_text(stream.getvalue(),encoding='utf-8')
    (folder/'review_manifest.json').write_text(json.dumps({'human_only':True,'api_requests':0,'new_accuracy_evaluated':False,
        'processing_manifest_sha256':sealed,'annotation_sources':annotation_hashes,'aggregate':aggregate,'rectangle_support_diagnostic':coverage,
        'historical_run_config_sha256':api.digest((args.run/'run_config.json').read_bytes()),
        'historical_result_hashes':[{'name':f'{t["sample_id"]}.{t["variant"]}.json','sha256':api.digest((args.run/f'{t["sample_id"]}.{t["variant"]}.json').read_bytes())} for t in config['images']]},indent=2),encoding='utf-8')
    if prep.digest((args.output/'preparation_manifest.json').read_bytes())!=sealed:raise ValueError('Review changed processing')
    print(json.dumps({'processing':aggregate,'rectangle_support_diagnostic':coverage},indent=2));print(f'Human-only review: {folder/"index.html"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=ROOT/'outputs/morphological-detail-v2')
    p.add_argument('--config',type=Path,default=ROOT/'configs/selective_morphology_v2.json')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/selective-morphology-v2')
    p.add_argument('--truth',type=Path,default=ROOT/'outputs/development/private_manifest.csv')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--run',type=Path,default=ROOT/'outputs/gemini-3.5-morphological-check-v1')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--generate-only',action='store_true');mode.add_argument('--verify',action='store_true');mode.add_argument('--review',action='store_true')
    args=p.parse_args()
    if args.output.resolve() in {x.resolve() for x in (args.prepared,args.data,args.run)}:raise ValueError('Use separate outputs')
    if args.review:review(args)
    else:generate(args,args.generate_only)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
