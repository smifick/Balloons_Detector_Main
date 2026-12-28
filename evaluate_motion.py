"""Compare candidates at the production threshold on held-out motion frames."""
import argparse
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.yolo'))


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-9)


def main():
    import cv2
    from ultralytics import YOLO
    parser=argparse.ArgumentParser()
    parser.add_argument('weights',nargs='+')
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--post-mining',action='store_true')
    args=parser.parse_args()
    session=ROOT/'diagnostics/orange_motion_20261119'
    labels=json.loads((session/'motion_reviewed_v2.json').read_text())
    if args.final:
        labels['test']=json.loads((session/'final_holdout.json').read_text())
    if args.post_mining:
        if args.final:
            labels['test'].pop('395',None)
            labels['test']['405']=[262,168,278,187]
        else:
            labels['test'].pop('560',None)
            labels['test']['550']=[338,165,359,186]
    for path in args.weights:
        model=YOLO(path)
        rows=[]
        for n,expected in labels['test'].items():
            image=cv2.imread(str(session/f'frame_{int(n):06d}.jpg'))
            result=model.predict(image,conf=.35,iou=.4,imgsz=640,device=0,verbose=False)[0]
            from detection_filter import filter_result, load_regions
            filter_result(result,load_regions(ROOT/'camera_exclusions.json',0,image.shape))
            found=[{'box':b.xyxy[0].tolist(),'confidence':float(b.conf[0])} for b in result.boxes]
            upper=[b for b in found if (0 if args.final else 100)<(b['box'][1]+b['box'][3])/2<290]
            hits=[b for b in upper if expected and iou(b['box'],expected)>=.4]
            rows.append({'frame':n,'expected':expected,'hit':bool(hits),
                         'false_positive_upper':len(upper)-min(1,len(hits)),'detections':found})
        # Original room frame: explicitly protect previously missed pale green.
        green=model.predict(str(ROOT/'diagnostics/balloon_880_raw.jpg'),conf=.35,iou=.4,imgsz=640,device=0,verbose=False)[0]
        green_hit=any(iou(b.xyxy[0].tolist(),[295,239,308,254])>=.4 for b in green.boxes)
        person=model.predict(str(ROOT/'diagnostics/person_balloon_return.jpg'),conf=.35,iou=.4,imgsz=640,device=0,verbose=False)[0]
        person_hit=any(iou(b.xyxy[0].tolist(),[327,241,342,260])>=.4 for b in person.boxes)
        val=model.val(data=str(ROOT/'datasets/balloon/data.yaml'),imgsz=640,batch=4,device=0,
                      workers=0,iou=.4,plots=False,verbose=False)
        report={'weights':path,'motion_hits':sum(r['hit'] for r in rows),
                'motion_total':sum(r['expected'] is not None for r in rows),
                'upper_false_positives':sum(r['false_positive_upper'] for r in rows),
                'green_hit':green_hit,'person_hit':person_hit,'map50':float(val.box.map50),'map':float(val.box.map),'frames':rows,
                'limits':'12 temporally held-out frames in the same session, 10 orange positives; FP measured only y=100..290. Original 13 validation images reused.'}
        report['partition']='final_holdout' if args.final else 'selection'
        if args.final: report['limits']='12 additional unused frames of same session, 11 positives. Not independent scenes; FP evaluated above y=290 after camera exclusion.'
        report['hard_negative_training_frames']=[395,560] if args.post_mining else []
        report['limits'] += ' Validation reused for selection; two mined cases removed and replaced.' if args.post_mining else ''
        name=('postmine_' if args.post_mining else '')+('final_' if args.final else '')+Path(path).parent.parent.name+'_'+Path(path).stem
        (session/f'eval_{name}.json').write_text(json.dumps(report,indent=2))
        print('REPORT',json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


if __name__=='__main__': main()
