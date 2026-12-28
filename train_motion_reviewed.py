"""Conservative replay fine-tuning, with temporally held-out local checks."""
import json
import os
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.yolo'))


def main():
    import cv2
    import torch
    import yaml
    from ultralytics import YOLO
    session=ROOT/'diagnostics/orange_motion_20261119'
    labels=json.loads((session/'motion_reviewed_v2.json').read_text())
    dataset=ROOT/'datasets/orange_motion_reviewed'
    if not dataset.exists():
        shutil.copytree(ROOT/'datasets/balloon_green_rehearsal',dataset)
    for n,box in labels['train'].items():
        image=cv2.imread(str(session/f'frame_{int(n):06d}.jpg'))
        # Preserve original pixel scale while excluding unreviewed floor boxes.
        image[290:]=114
        for repeat in range(3):
            name=f'motion_full_{n}_{repeat}'
            cv2.imwrite(str(dataset/'images/train'/f'{name}.jpg'),image)
            line=''
            if box:
                a,b,c,d=box
                line=f'0 {(a+c)/1280:.8f} {(b+d)/960:.8f} {(c-a)/640:.8f} {(d-b)/480:.8f}\n'
            (dataset/'labels/train'/f'{name}.txt').write_text(line)
    config={'path':dataset.as_posix(),'train':'images/train','val':'images/val','names':{0:'balloon'}}
    (dataset/'data.yaml').write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    (dataset/'provenance_motion.json').write_text(json.dumps(labels,indent=2))
    from restore_trainable_model import restore
    trainable=ROOT/'models/balloon_motion_trainable.pt'
    if not trainable.exists():
        restore(ROOT/'models/balloon_before_orange_motion.pt',trainable)
    model=YOLO(str(trainable))
    def keep_bn_statistics(trainer):
        # Small single-room batches must not replace pretrained running stats.
        for module in trainer.model.modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm): module.eval()
    model.add_callback('on_train_batch_start',keep_bn_statistics)
    model.train(data=str(dataset/'data.yaml'),epochs=20,imgsz=640,batch=4,device=0,workers=0,
        project=str(ROOT/'runs'),name='orange_motion_trainable',exist_ok=False,amp=False,
        optimizer='AdamW',lr0=.0001,lrf=.2,warmup_epochs=0,warmup_bias_lr=0,
        patience=8,freeze=10,hsv_h=.025,hsv_s=.2,hsv_v=.2,degrees=3,translate=.04,
        scale=.15,fliplr=.5,mosaic=0,close_mosaic=0,seed=42,deterministic=True,plots=False)


if __name__=='__main__': main()
