"""Lazy fusion inference, serialized by the predictor lock."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'GeoVIRA_Visual'
PAPER = {'foot': 'aligned', 'cobb': 'latent'}
INTERFACES = ('rage', 'global', 'latent', 'aligned')


def verified(path, manifest):
    with (ROOT / path).open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if digest != manifest[path]:
        raise ValueError(f'Checkpoint mismatch: {path}')
    return digest


class Fusion:
    def __init__(self, device):
        from GeoVIRA_Visual.predict import ImageEncoder
        self.device = device
        manifest = json.loads((ROOT / 'manifest.json').read_text())
        self.hashes = {r['path']: r['sha256'] for r in
                       manifest['encoder_files'] + manifest['checkpoints']}
        self.encoder_hashes = {
            'encoder': verified('models/image_encoder/medimageinsigt-v1.0.0.pt', self.hashes),
            'config': verified('models/image_encoder/config.yaml', self.hashes)}
        self.encoder = ImageEncoder(device)

    def measure(self, image, points, task, interface, seed):
        from GeoVIRA_Visual.predict import predict
        digest = verified(f'models/{interface}/{task}_seed_{seed}.pt', self.hashes)
        result = predict(image, points, task, (interface,), seed, self.device, self.encoder)
        return result['angles_deg'][interface], dict(self.encoder_hashes, fusion=digest)
