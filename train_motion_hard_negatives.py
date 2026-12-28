"""Hard-negative replay; frames 395 and 560 become training examples."""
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
    dst=ROOT/'datasets/orange_motion_hard_negatives'
    if dst.exists(): raise RuntimeError('Dataset already exists')
    shutil.copytree(ROOT/'datasets/orange_motion_negatives',dst)
    mined=[(395,(340,235,365,265),(348,211,362,228)),
           (560,(350,260,384,290),(400,203,427,234))]
    for n,rect,balloon in mined:
        original=cv2.imread(str(ROOT/f'diagnostics/orange_motion_20261119/frame_{n:06d}.jpg'))
        for index in range(12):
            image=original.copy(); image[290:]=114
            a,b,c,d=balloon
            name=f'mined_full_{n}_{index}'
            cv2.imwrite(str(dst/'images/train'/f'{name}.jpg'),image)
            (dst/'labels/train'/f'{name}.txt').write_text(f'0 {(a+c)/1280} {(b+d)/960} {(c-a)/640} {(d-b)/480}\n')
            x1,y1,x2,y2=rect
            negative=np.full_like(original,114)
            negative[y1:y2,x1:x2]=original[y1:y2,x1:x2]
            name=f'mined_hand_{n}_{index}'
            cv2.imwrite(str(dst/'images/train'/f'{name}.jpg'),negative)
            (dst/'labels/train'/f'{name}.txt').write_text('')
    (dst/'data.yaml').write_text(yaml.safe_dump({'path':dst.as_posix(),'train':'images/train',
        'val':'images/val','names':{0:'balloon'}},allow_unicode=True),encoding='utf-8')
    model=YOLO(str(ROOT/'models/orange_blur_blend_60.pt'))
    def bn_eval(trainer):
        for m in trainer.model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm): m.eval()
    model.add_callback('on_train_batch_start',bn_eval)
    model.train(data=str(dst/'data.yaml'),epochs=8,imgsz=640,batch=4,device=0,workers=0,
        project=str(ROOT/'runs'),name='orange_motion_hard_negatives',exist_ok=False,amp=False,
        optimizer='AdamW',lr0=.00008,lrf=.25,warmup_epochs=0,warmup_bias_lr=0,patience=5,
        freeze=10,hsv_h=.025,hsv_s=.2,hsv_v=.2,degrees=3,translate=.04,scale=.15,
        fliplr=.5,mosaic=0,close_mosaic=0,seed=42,deterministic=True,plots=False)


if __name__=='__main__': main()
