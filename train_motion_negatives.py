"""Final human-negative replay from training-only frame 140."""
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
    dst=ROOT/'datasets/orange_motion_negatives'
    if dst.exists(): raise RuntimeError('Dataset already exists')
    shutil.copytree(ROOT/'datasets/orange_motion_blur',dst)
    source=cv2.imread(str(ROOT/'diagnostics/orange_motion_20261119/frame_000140.jpg'))[100:450,165:280]
    for size in (70,100,140,200,280):
        patch=cv2.resize(source,(round(size*source.shape[1]/source.shape[0]),size))
        for index in range(8):
            image=np.full((480,640,3),114,np.uint8)
            x,y=170+index*20,100
            image[y:y+patch.shape[0],x:x+patch.shape[1]]=patch
            name=f'person_negative_{size}_{index}'
            cv2.imwrite(str(dst/'images/train'/f'{name}.jpg'),image)
            (dst/'labels/train'/f'{name}.txt').write_text('')
    (dst/'data.yaml').write_text(yaml.safe_dump({'path':dst.as_posix(),'train':'images/train',
        'val':'images/val','names':{0:'balloon'}},allow_unicode=True),encoding='utf-8')
    model=YOLO(str(ROOT/'models/orange_blur_blend_60.pt'))
    def bn_eval(trainer):
        for m in trainer.model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm): m.eval()
    model.add_callback('on_train_batch_start',bn_eval)
    model.train(data=str(dst/'data.yaml'),epochs=5,imgsz=640,batch=4,device=0,workers=0,
        project=str(ROOT/'runs'),name='orange_motion_negatives',exist_ok=False,amp=False,
        optimizer='AdamW',lr0=.00005,lrf=.25,warmup_epochs=0,warmup_bias_lr=0,patience=5,
        freeze=10,hsv_h=.025,hsv_s=.2,hsv_v=.2,degrees=3,translate=.04,scale=.15,
        fliplr=.5,mosaic=0,close_mosaic=0,seed=42,deterministic=True,plots=False)


if __name__=='__main__': main()
