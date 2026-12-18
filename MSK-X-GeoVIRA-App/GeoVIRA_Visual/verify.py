#!/usr/bin/env python3
"""Verify the packaged GeoVIRA checkpoints and optional image inference."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from predict import ROOT,ImageEncoder,load_model,predict

def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--inference',action='store_true');args=a.parse_args()
 torch.set_num_threads(2)
 manifest=json.loads((ROOT/'manifest.json').read_text())
 assert len(manifest['checkpoints'])==18
 for row in manifest['checkpoints']+manifest['encoder_files']:
  path=ROOT/row['path'];h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  assert h.hexdigest()==row['sha256'],f'Hash mismatch: {path}'
 for row in manifest['checkpoints']:
  model,state=load_model(row['interface'],row['task'],row['seed'])
  assert state['seed']==row['seed'] and state['trial_index']==row['trial']
  assert state['target_transform']['enabled']
  assert 'matched' in state['condition'] and 'shuffled' not in state['condition']
  del model,state
 print('PASS: encoder hashes and all 18 selected fusion checkpoints load strictly.')
 if args.inference:
  encoder=ImageEncoder('cpu')
  for task in ['foot','cobb']:
   points=json.loads((ROOT/f'examples/{task}_landmarks.json').read_text())['points']
   with Image.open(ROOT/f'examples/{task}.jpg') as im: result=predict(im,points,task,encoder=encoder)
   assert set(result['angles_deg'])=={'global','latent','aligned'}
   for angles in result['angles_deg'].values():
    assert set(angles)==({'hva','ima'} if task=='foot' else {'cobb'})
    assert all(np.isfinite(v) for v in angles.values())
   print(json.dumps(result))
  print('PASS: real image inference for both tasks and all three interfaces.')
if __name__=='__main__':main()
