"""Replay reviewed room examples with mild motion blur and human negatives."""
import json
import os
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.yolo'))


def main():
    import cv2
    import numpy as np
    import torch
    import yaml
    from ultralytics import YOLO
    session=ROOT/'diagnostics/orange_motion_20261119'
    dataset=ROOT/'datasets/orange_motion_blur'
    if dataset.exists(): raise RuntimeError('Dataset already exists')
    shutil.copytree(ROOT/'datasets/orange_motion_reviewed',dataset)
    labels=json.loads((session/'motion_reviewed_v2.json').read_text())
    def save(name,image,box):
        h,w=image.shape[:2]
        cv2.imwrite(str(dataset/'images/train'/f'{name}.jpg'),image)
        line=''
        if box:
            a,b,c,d=box
            line=f'0 {(a+c)/2/w:.8f} {(b+d)/2/h:.8f} {(c-a)/w:.8f} {(d-b)/h:.8f}\n'
        (dataset/'labels/train'/f'{name}.txt').write_text(line)
    for n,box in labels['train'].items():
        image=cv2.imread(str(session/f'frame_{int(n):06d}.jpg'))
        image[290:]=114
        for size in (3,5):
            for direction in ('horizontal','diagonal'):
                kernel=np.zeros((size,size),np.float32)
                if direction=='horizontal': kernel[size//2,:]=1/size
                else: np.fill_diagonal(kernel,1/size)
                blurred=cv2.filter2D(image,-1,kernel)
                expanded=None if box is None else [box[0]-size//2,box[1]-size//2,box[2]+size//2,box[3]+size//2]
                save(f'blur_{n}_{size}_{direction}',blurred,expanded)
    # Visually reviewed regions without balloons; no test frames are used.
    negatives=[(140,(170,100,282,290)),(95,(220,190,255,223)),
               (230,(200,240,240,285)),(320,(220,190,255,235))]
    for n,rect in negatives:
        image=cv2.imread(str(session/f'frame_{n:06d}.jpg'))
        a,b,c,d=rect
        for repeat in range(4): save(f'negative_{n}_{repeat}',image[b:d,a:c],None)
    (dataset/'data.yaml').write_text(yaml.safe_dump({'path':dataset.as_posix(),'train':'images/train',
        'val':'images/val','names':{0:'balloon'}},allow_unicode=True),encoding='utf-8')
    (dataset/'blur_provenance.json').write_text(json.dumps({'negatives':negatives,
        'blur_kernels':[3,5],'source':'motion_reviewed_v2.json training partition only'},indent=2))
    model=YOLO(str(ROOT/'models/orange_motion_blend_80.pt'))
    def bn_eval(trainer):
        for m in trainer.model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm): m.eval()
    model.add_callback('on_train_batch_start',bn_eval)
    model.train(data=str(dataset/'data.yaml'),epochs=12,imgsz=640,batch=4,device=0,workers=0,
        project=str(ROOT/'runs'),name='orange_motion_blur',exist_ok=False,amp=False,
        optimizer='AdamW',lr0=.00008,lrf=.25,warmup_epochs=0,warmup_bias_lr=0,patience=6,
        freeze=10,hsv_h=.025,hsv_s=.2,hsv_v=.2,degrees=3,translate=.04,scale=.15,
        fliplr=.5,mosaic=0,close_mosaic=0,seed=42,deterministic=True,plots=False)


if __name__=='__main__': main()
