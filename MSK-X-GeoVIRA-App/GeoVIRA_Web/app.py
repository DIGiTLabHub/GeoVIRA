#!/usr/bin/env python3
"""Self-contained image-upload app for Foot and Cobb angle inference."""
import argparse
import secrets
import os
import signal
from model_manager import register_models
import hashlib
import json
import io
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'web/detector'))
sys.path.append(str(ROOT.parent))
from inference.visual import Fusion, INTERFACES, PAPER
from get_model import HIH_model
from inference.foot import JointGAE as FootRAGE, predicted_relational_features


def checkpoint_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class Predictor:
    def __init__(self, device='cpu', cobb_detector=None, cobb_checkpoint=None, cobb_legacy_degrees=False):
        torch.set_num_threads(2)
        self.fusion = None
        self.device = torch.device(device)
        self.lock = threading.Lock()
        base = ROOT / 'models'
        self.detector_path = base / 'foot_detector.pt'
        self.rage_path = base / 'foot_rage.pt'
        self.checkpoints = {'foot': {'detector': checkpoint_hash(self.detector_path),
                                     'rage': checkpoint_hash(self.rage_path)}}
        detector_state = torch.load(self.detector_path, map_location='cpu', weights_only=True)
        self.detector = HIH_model(input_size=512, heatmap_size=128, num_feature=256,
                                  num_landmarks=6, offset_size=4, refine_heatmap=True)
        self.detector.load_state_dict(detector_state['model'], strict=True)
        self.detector.to(self.device).eval()
        state = torch.load(self.rage_path, map_location='cpu', weights_only=True)
        if state['seed'] != 17 or state['model_name'] != 'gae' or state['seed'] != detector_state['seed'] or state.get('target_transform') is not None:
            raise ValueError('Expected the paired seed-17 original degree-space RAGE checkpoint.')
        self.rage = FootRAGE(180, 15)
        self.rage.load_state_dict(state['model'], strict=True)
        self.rage.to(self.device).eval()
        self.cobb_detector = self.cobb_model = None
        self.cobb_mean, self.cobb_sd = 0.0, 1.0
        if cobb_detector is None and cobb_checkpoint is None:
            default_detector = base / 'cobb_detector.pt'
            default_cobb = base / 'cobb_rage.pt'
            if default_detector.is_file() and default_cobb.is_file():
                cobb_detector, cobb_checkpoint = default_detector, default_cobb
        if bool(cobb_detector) != bool(cobb_checkpoint):
            raise ValueError('Supply both --cobb-detector and --cobb-checkpoint.')
        if cobb_detector:
            self.checkpoints['cobb'] = {'detector': checkpoint_hash(cobb_detector),
                                        'rage': checkpoint_hash(cobb_checkpoint)}
            from inference.cobb import JointGAE as CobbRAGE
            detector_state = torch.load(cobb_detector, map_location='cpu', weights_only=True)
            state = torch.load(cobb_checkpoint, map_location='cpu', weights_only=True)
            if state.get('model_name') != 'gae':
                raise ValueError('The Cobb checkpoint must be the eight-point RAGE model (gae).')
            if state.get('seed') is None or state['seed'] != detector_state.get('seed'):
                raise ValueError('Cobb detector and downstream checkpoint seeds must match.')
            transform = state.get('target_transform')
            if transform is None:
                if not cobb_legacy_degrees:
                    raise ValueError('Supply checkpoint target_transform or explicitly use --cobb-legacy-degrees for an original degree-space model.')
            else:
                if transform.get('target_order') != ['Cobb']:
                    raise ValueError('Expected Cobb target transform.')
                mean, sd = np.asarray(transform['mean_deg']), np.asarray(transform['sd_deg'])
                if mean.shape != (1,) or sd.shape != (1,) or not np.isfinite(mean).all() or not np.isfinite(sd).all() or sd[0] <= 0:
                    raise ValueError('Invalid Cobb target transform.')
                self.cobb_mean, self.cobb_sd = float(mean[0]), float(sd[0])
            self.cobb_detector = HIH_model(input_size=512, heatmap_size=128, num_feature=256,
                                           num_landmarks=68, offset_size=4, refine_heatmap=True)
            self.cobb_detector.load_state_dict(detector_state['model'], strict=True)
            self.cobb_detector.to(self.device).eval()
            self.cobb_model = CobbRAGE(448, 28)
            self.cobb_model.load_state_dict(state['model'], strict=True)
            self.cobb_model.to(self.device).eval()
            self.cobb_seed = state['seed']

    @torch.inference_mode()
    def predict(self, image, task='foot', interface='rage'):
        if task not in ('foot', 'cobb'):
            raise ValueError('Unknown measurement task.')
        if task == 'cobb' and self.cobb_model is None:
            raise ValueError('Load the Cobb detector and angle checkpoints before spine inference.')
        original = image
        image = image.convert('L')
        width, height = image.size
        scale = min(512 / width, 512 / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        left, top = (512 - size[0]) // 2, (512 - size[1]) // 2
        canvas = Image.new('L', (512, 512))
        canvas.paste(image.resize(size, Image.Resampling.BILINEAR), (left, top))
        x = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255).view(1, 1, 512, 512).to(self.device)
        detector = self.detector if task == 'foot' else self.cobb_detector
        integer, offset = detector.inference(x, -1)
        _, count, height_hm, width_hm = integer.shape
        cells = integer.reshape(1, count, -1).argmax(-1)
        decimals = offset.reshape(1, count, -1).argmax(-1)
        offset_size = offset.shape[-1]
        px = cells.remainder(width_hm).float() + (decimals.remainder(offset_size).float() + .5) / offset_size
        py = torch.div(cells, width_hm, rounding_mode='floor').float() + (torch.div(decimals, offset_size, rounding_mode='floor').float() + .5) / offset_size
        points = (torch.stack([px, py], -1) * (512 / width_hm)).cpu().numpy()[0]
        points = (points - np.array([left, top], dtype=np.float32)) / scale
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        if task == 'cobb':
            from inference.selector import select_primary_cobb
            from inference.cobb import predicted_relational_features as cobb_features
            analytic, upper, lower, selected, diagnostics = select_primary_cobb(points, (width, height), return_diagnostics=True)
            if diagnostics['fallback']:
                raise ValueError('The detector did not yield two valid vertebral directions.')
            quads = selected.reshape(2, 4, 2)
            primitives = [np.stack([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2]).tolist() for q in quads]
        seed = self.cobb_seed if task == 'cobb' else 17
        landmarks = selected if task == 'cobb' else points
        hashes = self.checkpoints[task]
        if interface not in INTERFACES:
            raise ValueError('Unknown angle model.')
        if interface != 'rage':
            if self.fusion is None:
                self.fusion = Fusion(self.device)
            angles, visual = self.fusion.measure(original, landmarks, task, interface, seed)
            hashes = dict(visual, detector=hashes['detector'])
            model = 'GeoVIRA-' + interface.title()
        elif task == 'cobb':
            relational, edges = cobb_features(selected)
            output = self.cobb_model(None, torch.from_numpy(relational[None]).to(self.device),
                                     torch.from_numpy(edges[None]).to(self.device)).cpu().numpy()
            angle = float(output.reshape(-1)[0] * self.cobb_sd + self.cobb_mean)
            if not np.isfinite(angle):
                raise ValueError('Nonfinite Cobb model output.')
            angles = {'cobb': angle}
            model = 'Cobb RAGE (geometry only)'
        else:
            relational, edges = predicted_relational_features(points)
            values = self.rage(None, torch.from_numpy(relational[None]).to(self.device),
                               torch.from_numpy(edges[None]).to(self.device)).cpu().numpy()[0]
            if not np.isfinite(values).all() or not np.isfinite(points).all():
                raise ValueError('Model returned nonfinite measurements.')
            angles = {'hva': float(values[0]), 'ima': float(values[1])}
            model = 'RAGE (geometry only)'
        result = dict(task=task, angles=angles, landmarks=landmarks.tolist(), width=width,
                      height=height, model=model, interface=interface, seed=seed,
                      device=str(self.device), checkpoint_sha256=hashes)
        if task == 'cobb':
            result.update(all_landmarks=points.tolist(), selected_vertebrae=[upper+1, lower+1],
                          primitives=primitives)
        return result


def create_app(predictor):
    app = Flask(__name__, template_folder=str(ROOT / 'web/templates'), static_folder=str(ROOT / 'web/static'))
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

    register_models(app)

    @app.get('/')
    def index():
        return render_template('index.html')

    @app.get('/workbench')
    def workbench():
        return app.send_static_file('workbench.html')

    @app.get('/api/status')
    def status():
        return jsonify(ready=True, instance=os.environ.get('GEOVIRA_INSTANCE'), model='RAGE (geometry only)', seed=17, interfaces=INTERFACES, paper=PAPER,
                       tasks=['foot', 'cobb'] if predictor.cobb_model is not None else ['foot'],
                       cobb_ready=predictor.cobb_model is not None)

    catalog = json.loads((ROOT / 'examples/catalog.json').read_text())
    examples = catalog['examples']

    # Preserve the original six IDs. Append the other images once by content.
    library = {}
    selection = json.loads((ROOT / 'data/selection.json').read_text())
    for task, dataset, title in [('foot', 'HVAngleEst', 'Foot'), ('cobb', 'AASCE', 'Spine')]:
        pool = {item['id']: item for item in examples if item['task'] == task}
        seen = {item['sha256'] for item in pool.values()}
        for item in selection['datasets'][dataset]['images']:
            if item['sha256'] in seen:
                continue
            number = len(pool) + 1
            identifier = f'{task}-{number}'
            pool[identifier] = dict(id=identifier, task=task, dataset=dataset,
                                    label=f'{title} {number}', source_identifier=item['file'],
                                    reference_angles=item['reference_angles'], split=item['split'],
                                    sha256=item['sha256'])
            seen.add(item['sha256'])
        library[task] = pool

    @app.get('/api/examples')
    def list_examples():
        task = request.args.get('task', 'foot')
        if task not in ('foot', 'cobb'):
            return jsonify(error='Select Foot or Spine.'), 400
        if request.args.get('shuffle') == '1':
            exclude = set(request.args.getlist('exclude'))
            choices = [item for key, item in library[task].items() if key not in exclude]
            if len(choices) < 3:
                return jsonify(error='Not enough remaining examples.'), 400
            response = jsonify(examples=secrets.SystemRandom().sample(choices, 3),
                               total=len(library[task]), selection_note=selection['selection'])
            response.headers['Cache-Control'] = 'no-store'
            return response
        return jsonify(examples=[item for item in examples if item['task'] == task],
                       total=len(library[task]),
                       selection_note=catalog['selection_note'])

    @app.get('/api/example')
    def example():
        task = request.args.get('task', 'foot')
        if task not in ('foot', 'cobb'):
            return jsonify(error='Select Foot or Spine.'), 400
        identifier = request.args.get('id') or f'{task}-1'
        selected = library[task].get(identifier)
        if selected is None:
            return jsonify(error='Example not found.'), 404
        if 'file' in selected:
            folder, filename = ROOT / 'examples', selected['file']
        else:
            folder, filename = ROOT / 'data' / selected['dataset'], selected['source_identifier']
        path = (folder / filename).resolve()
        if path.parent != folder.resolve() or not path.is_file():
            return jsonify(error='Example unavailable.'), 404
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != selected['sha256']:
            return jsonify(error='Example hash mismatch.'), 409
        return send_file(io.BytesIO(content), mimetype='image/jpeg', etag=selected['sha256'])

    @app.post('/api/predict')
    def predict():
        task = request.form.get('task', 'foot')
        if task not in ('foot', 'cobb'):
            return jsonify(error='Select Foot or Spine.'), 400
        if task == 'cobb' and predictor.cobb_model is None:
            return jsonify(error='Cobb automatic inference requires its trained 68-point detector and eight-point RAGE checkpoint.', code='cobb_not_configured'), 503
        interface = request.form.get('interface', 'rage')
        if interface == 'paper':
            interface = PAPER[task]
        if interface not in INTERFACES:
            return jsonify(error='Unknown angle model.'), 400
        upload = request.files.get('image')
        if upload is None or not upload.filename:
            return jsonify(error='Choose a PNG or JPEG radiograph.'), 400
        try:
            raw = upload.read()
            with Image.open(io.BytesIO(raw)) as opened:
                if opened.format not in ('PNG', 'JPEG'):
                    return jsonify(error='Please use a PNG or JPEG image.'), 400
                if opened.width * opened.height > 40000000 or min(opened.size) < 32:
                    return jsonify(error='Image dimensions must be at least 32 pixels, up to 40 megapixels.'), 400
                image = ImageOps.exif_transpose(opened)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return jsonify(error='This file could not be read as an image.'), 400
        if not predictor.lock.acquire(blocking=False):
            return jsonify(error='An analysis is already running. Please try again shortly.'), 429
        try:
            result = predictor.predict(image, task, interface)
            return jsonify(**result, image_sha256=hashlib.sha256(raw).hexdigest())
        except Exception:
            app.logger.exception('Image inference failed')
            return jsonify(error='Analysis failed. Check the server log and try another image.'), 500
        finally:
            predictor.lock.release()

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error='Image must be smaller than 16 MB.'), 413

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cobb-detector', type=Path, help='Trained 68-point HIH detector checkpoint')
    parser.add_argument('--cobb-checkpoint', type=Path, help='Trained eight-point Cobb RAGE checkpoint')
    parser.add_argument('--cobb-legacy-degrees', action='store_true')
    args = parser.parse_args()
    print(f'Loading existing detector and RAGE checkpoints on {args.device}...', flush=True)
    app = create_app(Predictor(args.device, args.cobb_detector, args.cobb_checkpoint, args.cobb_legacy_degrees))
    def shutdown(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
    finally:
        app.extensions['local_models'].close()
