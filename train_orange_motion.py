"""Train an offline candidate from visually reviewed motion-session annotations."""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))


def main():
    import cv2
    import numpy as np
    import yaml
    from ultralytics import YOLO

    session = ROOT / 'diagnostics/orange_motion_20261119'
    annotations = json.loads((session / 'reviewed.json').read_text())
    dataset = ROOT / 'datasets/orange_motion_20261119'
    if dataset.exists():
        raise RuntimeError('Dataset already exists; use a new run rather than overwrite')
    shutil.copytree(ROOT / 'datasets/balloon_green_rehearsal', dataset)
    for item in annotations:
        image = cv2.imread(str(session / item['frame']))
        x1,y1,x2,y2 = item['crop']
        crop = image[y1:y2,x1:x2]
        a,b,c,d = item['box']
        # Retain the original small object scale as well as its local context.
        # Outside the reviewed crop is padding, not unlabelled real balloons.
        padded = np.full_like(image,114)
        padded[y1:y2,x1:x2] = crop
        for repeat in range(3):
            for kind, picture, box in (
                ('crop',crop,(a,b,c,d)),
                ('scale',padded,(a+x1,b+y1,c+x1,d+y1))):
                stem = f'motion_{Path(item["frame"]).stem}_{kind}_{repeat}'
                h,w = picture.shape[:2]
                l,t,r,bot = box
                cv2.imwrite(str(dataset/'images/train'/f'{stem}.jpg'),picture)
                (dataset/'labels/train'/f'{stem}.txt').write_text(
                    f'0 {(l+r)/2/w:.8f} {(t+bot)/2/h:.8f} {(r-l)/w:.8f} {(bot-t)/h:.8f}\n')
    config={'path':dataset.as_posix(),'train':'images/train','val':'images/val','names':{0:'balloon'}}
    (dataset/'data.yaml').write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    (dataset/'motion_provenance.json').write_text(json.dumps({
        'reviewed_frames':annotations,'single_recording_session':True,
        'validation':'Original 13 images; later session frames reserved for additional review',
        'padding':'Only reviewed crop retained, no unlabelled balloons outside it',
        'production_model_replaced':False},indent=2),encoding='utf-8')
    backup=ROOT/'models/balloon_before_orange_motion.pt'
    if not backup.exists(): shutil.copy2(ROOT/'models/balloon.pt',backup)
    from restore_trainable_model import restore
    trainable=ROOT/'models/balloon_motion_trainable.pt'
    restore(backup,trainable)
    model=YOLO(str(trainable))
    model.train(data=str(dataset/'data.yaml'),epochs=15,imgsz=640,batch=4,device=0,workers=0,
        project=str(ROOT/'runs'),name='orange_motion_20261119',exist_ok=False,
        optimizer='AdamW',lr0=.00015,lrf=.1,warmup_epochs=1,patience=6,freeze=10,
        hsv_h=.025,hsv_s=.25,hsv_v=.25,degrees=5,translate=.08,scale=.25,
        fliplr=.5,mosaic=0,close_mosaic=0,seed=42,deterministic=True,plots=False)
    (session/'training_result.json').write_text(json.dumps({
        'best':str(model.trainer.best),'last':str(model.trainer.last),
        'deployed':False,'next':'Review held-out motion frames and false positives before deployment'},indent=2))


if __name__ == '__main__':
    main()
