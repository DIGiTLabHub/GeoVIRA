#!/usr/bin/env python3
"""Run the three trained GeoVIRA interfaces on an image and predicted landmarks."""
from pathlib import Path
import argparse, io, json, sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms as T
import yaml
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
if not __package__:
    sys.path.insert(0,str(ROOT.parent))
from GeoVIRA_Visual.code.global_model import GAEFrozenVisionFusion
from GeoVIRA_Visual.code.latent_model import MIICrossAttentionGAE
from GeoVIRA_Visual.code.aligned_model import AxisAlignedGAE,CobbLineAlignedGAE,letterbox_with_mapping,spatial_forward,sample_axis_tokens,sample_lines,exact_reference_lines
from GeoVIRA_Visual.code import foot_geometry,cobb_geometry

class ImageEncoder(torch.nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        from davit.davit_v1 import create_encoder
        directory=ROOT/'models/image_encoder'
        cfg=yaml.safe_load((directory/'config.yaml').read_text())
        if cfg['TEST']['CENTER_CROP']:
            raise ValueError('Aligned inference requires the released no-center-crop preprocessing.')
        self.image_encoder=create_encoder(cfg['IMAGE_ENCODER'])
        with safe_open(str(directory/'medimageinsigt-v1.0.0.pt'),framework='pt',device='cpu') as f:
            state={k[len('image_encoder.'):]:f.get_tensor(k) for k in f.keys() if k.startswith('image_encoder.')}
            projection=f.get_tensor('image_projection')
        self.image_encoder.load_state_dict(state,strict=True)
        self.register_buffer('image_projection',projection)
        interpolation={'bilinear':T.InterpolationMode.BILINEAR,'bicubic':T.InterpolationMode.BICUBIC,'nearest':T.InterpolationMode.NEAREST}[cfg['AUG']['INTERPOLATION']]
        self.preprocess=T.Compose([T.Resize(tuple(reversed(cfg['IMAGE_ENCODER']['IMAGE_SIZE'])),interpolation=interpolation),T.ToTensor(),T.Normalize(cfg['IMAGE_ENCODER']['IMAGE_MEAN'],cfg['IMAGE_ENCODER']['IMAGE_STD'])])
        self.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self,image):
        canvas,mapping=letterbox_with_mapping(image.convert('RGB'))
        buffer=io.BytesIO();canvas.save(buffer,format='JPEG',quality=95);buffer.seek(0)
        with Image.open(buffer) as decoded:
            pixels=self.preprocess(decoded.convert('RGB')).unsqueeze(0).to(self.image_projection.device)
        tokens,shape=spatial_forward(self.image_encoder,pixels)
        global_feature=F.normalize(self.image_encoder.norms(tokens.mean(1)) @ self.image_projection,dim=-1)
        # The latent experiment stored its pre-pooling cache in float16.
        patches=tokens.to(torch.float16).float()
        return global_feature,patches,tokens,shape,mapping

def load_model(interface,task,seed,device='cpu'):
    state=torch.load(ROOT/f'models/{interface}/{task}_seed_{seed}.pt',map_location='cpu',weights_only=False)
    dim,edges,out=(180,15,2) if task=='foot' else (448,28,1)
    if interface=='global':model=GAEFrozenVisionFusion(dim,edges,out,image_dim=1024)
    elif interface=='latent':model=MIICrossAttentionGAE(dim,edges,out)
    else:model=AxisAlignedGAE(dim,edges) if task=='foot' else CobbLineAlignedGAE(dim,edges)
    model.load_state_dict(state['model'],strict=True)
    return model.to(device).eval(),state

@torch.inference_mode()
def predict(image,points,task='foot',interfaces=('global','latent','aligned'),seed=17,device='cpu',encoder=None):
    points=np.asarray(points,dtype=np.float32)
    count=6 if task=='foot' else 8
    if points.shape!=(count,2) or not np.isfinite(points).all():raise ValueError(f'Expected {count} finite [x,y] points in original image pixels.')
    if np.any(points<0) or np.any(points[:,0]>=image.width) or np.any(points[:,1]>=image.height):raise ValueError('Landmarks must lie within the image.')
    features=(foot_geometry if task=='foot' else cobb_geometry).predicted_relational_features(points)
    relational,edges=[torch.from_numpy(x[None]).to(device) for x in features]
    encoder=encoder or ImageEncoder(device)
    global_feature,patches,tokens,shape,mapping=encoder(image)
    results={}
    for interface in interfaces:
        model,state=load_model(interface,task,seed,device)
        if interface=='global':output=model(relational,edges,global_feature)
        elif interface=='latent':output=model(relational,edges,patches)
        elif task=='foot':
            visual=sample_axis_tokens(tokens,shape,points[None],mapping[None])
            output=model(relational,edges,visual,'axis_aligned_matched')
        else:
            visual,_=sample_lines(tokens,shape,exact_reference_lines(points)[None],mapping[None])
            output=model(relational,edges,visual)
        transform=state['target_transform']
        values=output.cpu().numpy().reshape(-1)*np.asarray(transform['sd_deg'])+np.asarray(transform['mean_deg'])
        if not np.isfinite(values).all():raise ValueError('Nonfinite model output.')
        results[interface]=dict(zip(('hva','ima') if task=='foot' else ('cobb',),values.tolist()))
    return {'task':task,'seed':seed,'angles_deg':results}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--task',choices=['foot','cobb'],required=True)
    a.add_argument('--image',type=Path,required=True)
    a.add_argument('--landmarks',type=Path,required=True)
    a.add_argument('--model',choices=['all','global','latent','aligned'],default='all')
    a.add_argument('--seed',type=int,choices=[17,42,73],default=17)
    a.add_argument('--device',default='cpu');a.add_argument('--output',type=Path)
    args=a.parse_args();torch.set_num_threads(2)
    data=json.loads(args.landmarks.read_text());points=data['points'] if isinstance(data,dict) else data
    if isinstance(data,dict) and data.get('detector_seed',args.seed)!=args.seed:raise ValueError('Use landmarks predicted by the same detector seed as the fusion checkpoint.')
    with Image.open(args.image) as image:
        result=predict(image,points,args.task,('global','latent','aligned') if args.model=='all' else (args.model,),args.seed,args.device)
    text=json.dumps(result,indent=2);print(text)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text+'\n')
if __name__=='__main__':main()
