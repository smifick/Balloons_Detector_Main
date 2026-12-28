"""Restore identity BatchNorm layers before fine-tuning a fused YOLO model."""
import argparse
import copy
import math
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parent/'.yolo'))


def restore(source, destination):
    import torch
    from ultralytics.nn.tasks import DetectionModel
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    src=(checkpoint.get('ema') or checkpoint['model']).float().eval()
    dst=DetectionModel(src.yaml,ch=3,nc=len(src.names),verbose=False).float().eval()
    original=src.state_dict()
    target=dst.state_dict()
    dst.load_state_dict({k:v for k,v in original.items() if k in target and v.shape==target[k].shape},strict=False)
    modules=dict(src.named_modules())
    restored=0
    with torch.no_grad():
        for name,module in dst.named_modules():
            old=modules.get(name)
            if (hasattr(module,'bn') and isinstance(module.bn,torch.nn.BatchNorm2d)
                    and old is not None and not hasattr(old,'bn') and hasattr(old,'conv')):
                module.conv.weight.copy_(old.conv.weight)
                module.bn.running_mean.zero_()
                module.bn.running_var.fill_(1)
                module.bn.weight.fill_(math.sqrt(1+module.bn.eps))
                module.bn.bias.copy_(old.conv.bias)
                restored+=1
        torch.manual_seed(42)
        image=torch.rand(1,3,480,640)
        before,after=src(image)[0],dst(image)[0]
        torch.testing.assert_close(before,after,atol=.002,rtol=.0001)
        difference=float((before-after).abs().max())
    dst.names=src.names
    dst.args=src.args
    output=copy.deepcopy(checkpoint)
    output.update(model=dst.half(),ema=None,optimizer=None)
    torch.save(output,destination)
    return {'restored_batchnorm_layers':restored,'max_output_difference':difference}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('destination')
    args=parser.parse_args()
    print(restore(args.source,args.destination))
