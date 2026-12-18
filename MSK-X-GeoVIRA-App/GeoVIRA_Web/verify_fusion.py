"""Exercise the live detector and each fusion route on bundled examples."""
from pathlib import Path
from app import Predictor, create_app, PAPER
import numpy as np

predictor = Predictor()
client = create_app(predictor).test_client()
assert client.post('/api/predict', data={'interface':'unknown'}).status_code == 400
for task in PAPER:
    def run(choice):
        with Path(f'examples/{task}_01.jpg').open('rb') as image:
            response = client.post('/api/predict', data=dict(image=image, task=task, interface=choice))
        assert response.status_code == 200, response.json
        return response.json

    baseline = run('rage')
    results = {}
    for choice in ('global','latent','aligned','paper'):
        result = run(choice)
        expected = PAPER[task] if choice == 'paper' else choice
        assert result['interface'] == expected and result['seed'] == 17
        assert result['model'] == 'GeoVIRA-' + expected.title()
        assert result['landmarks'] == baseline['landmarks']
        assert result.get('selected_vertebrae') == baseline.get('selected_vertebrae')
        assert result['angles'].keys() == baseline['angles'].keys()
        assert all(np.isfinite(v) for v in result['angles'].values())
        hashes = result['checkpoint_sha256']
        assert set(hashes) == {'detector','fusion','encoder','config'}
        assert hashes['detector'] == baseline['checkpoint_sha256']['detector']
        if choice == 'paper':
            assert result == results[expected]
        results[choice] = result
        print(task, choice, result['angles'], flush=True)
