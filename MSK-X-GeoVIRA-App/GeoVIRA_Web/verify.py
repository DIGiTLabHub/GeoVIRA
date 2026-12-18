#!/usr/bin/env python3
"""Verify the local bundle; optionally infer both real example images."""
import argparse
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference', action='store_true')
    args = parser.parse_args()
    assert not any(p.is_symlink() for p in ROOT.rglob('*')), 'Bundle must not use external symbolic links.'
    for relative in ['app.py', 'model_manager.py', 'web/static/models.html',
                     'web/static/models.js', 'web/static/models.css', 'web/templates/index.html', 'web/static/app.js',
                     'web/static/app.css', 'web/static/measurement.js', 'web/static/workbench.html',
                     'web/static/report-check.js', 'web/static/viewer.js', 'web/static/workbench.css', 'web/static/workbench.js', 'examples/foot.jpg', 'examples/spine.jpg']:
        assert (ROOT / relative).is_file(), relative
    manifest = json.loads((ROOT / 'model_manifest.json').read_text())
    for name, expected in manifest['models'].items():
        path = ROOT / 'models' / name
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        assert path.stat().st_size == expected['bytes'], name
        assert digest.hexdigest() == expected['sha256'], name
        print(f'PASS {name}: SHA-256 verified', flush=True)
    for name, expected in manifest.get('example_files', {}).items():
        path = ROOT / 'examples' / name
        assert path.stat().st_size == expected['bytes'], name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256'], name
    catalog = json.loads((ROOT / 'examples/catalog.json').read_text())
    assert len(catalog['examples']) == 6
    if not args.inference:
        return
    import numpy as np
    import app as application
    import inference.foot
    import inference.cobb
    import inference.geometry
    import inference.selector
    import get_model
    for module in [application, inference.foot, inference.cobb, inference.geometry, inference.selector, get_model]:
        assert ROOT in Path(module.__file__).resolve().parents, module.__file__
    predictor = application.Predictor('cpu')
    client = application.create_app(predictor).test_client()
    with predictor.lock, (ROOT / 'examples/foot.jpg').open('rb') as image:
        assert client.post('/api/predict', data={'task':'foot', 'image':(image, 'test.jpg')}).status_code == 429
    assert client.post('/api/predict', data={'task':'unsupported'}).status_code == 400
    assert client.get('/').status_code == 200
    assert b'href="/models"' in client.get('/workbench').data
    assert b'/static/models.js' in client.get('/models').data
    for page in ('/', '/workbench'):
        response = client.get(page)
        assert response.status_code == 200
        assert b'/static/measurement.js' in response.data
    for asset in ('app.js', 'models.js', 'models.css', 'measurement.js', 'report-check.js', 'viewer.js', 'workbench.js', 'workbench.css'):
        assert client.get('/static/' + asset).status_code == 200, asset
    assert client.get('/api/status').json['tasks'] == ['foot', 'cobb']
    assert client.post('/api/predict').status_code == 400
    assert client.post('/api/predict', data={'image': (io.BytesIO(b'not an image'), 'invalid.jpg')}).status_code == 400
    for task, example, count, angle_names in [('foot', 'foot.jpg', 6, ['hva', 'ima']),
                                             ('cobb', 'spine.jpg', 8, ['cobb'])]:
        assert client.get('/api/example?task=' + task).status_code == 200
        with (ROOT / 'examples' / example).open('rb') as handle:
            response = client.post('/api/predict', data={'task': task, 'image': (io.BytesIO(handle.read()), 'uploaded.jpg')})
        assert response.status_code == 200, response.json
        result = response.json
        assert result['task'] == task and result['seed'] == 17
        assert result['image_sha256'] == hashlib.sha256((ROOT / 'examples' / example).read_bytes()).hexdigest()
        for role in ('detector', 'rage'):
            assert result['checkpoint_sha256'][role] == manifest['models'][f'{task}_{role}.pt']['sha256']
        assert len(result['landmarks']) == count
        assert np.isfinite(np.asarray(result['landmarks'])).all()
        assert set(result['angles']) == set(angle_names)
        assert all(np.isfinite(value) for value in result['angles'].values())
        if task == 'cobb':
            assert len(result['all_landmarks']) == 68
            assert len(result['primitives']) == 2
        print(f'PASS {task}: {count} displayed points; {result["angles"]}', flush=True)
    assert client.get('/api/example?task=foot&id=../../app.py').status_code == 404
    all_hashes = set()
    for task in ('foot', 'cobb'):
        items = client.get('/api/examples?task=' + task).json['examples']
        assert len(items) == 3
        previous = {item["id"] for item in items}
        for _ in range(3):
            batch = client.get('/api/examples', query_string={
                'task':task, 'shuffle':'1', 'exclude':list(previous)}).json
            assert batch['total'] == 100
            current = {entry['id'] for entry in batch['examples']}
            assert len(current) == 3 and current.isdisjoint(previous)
            previous = current
        for i in range(1, 101):
            image = client.get(f'/api/example?task={task}&id={task}-{i}')
            assert image.status_code == 200
            all_hashes.add(hashlib.sha256(image.data).hexdigest())
        for item in items:
            response = client.get('/api/example?task=' + task + '&id=' + item['id'])
            assert response.status_code == 200
            result = client.post('/api/predict', data={'task': task, 'image': (io.BytesIO(response.data), 'example.jpg')})
            assert result.status_code == 200, result.json
            error = max(abs(result.json['angles'][key] - value) for key, value in item['reference_angles'].items())
            assert error <= catalog['selection_threshold_deg'], (item['id'], error)
            print(f'PASS {item["id"]}: live maximum angle error {error:.4f} degrees', flush=True)
    assert len(all_hashes) == 200
    print('PASS: 200 unique gallery images and non-repeating adjacent draws.')
    print('PASS: standalone model loading, local modules, image routes, real uploads and selected examples.', flush=True)


if __name__ == '__main__':
    main()
