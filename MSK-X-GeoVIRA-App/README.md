# MSK-X-GeoVIRA-App

This directory contains the source for the local GeoVIRA radiograph workbench and standalone angle viewer. It is a development snapshot, separate from the research package in the repository root.

**No trained weights are distributed here.** The detector and regression checkpoints, MedImageInsight encoder and configuration, language model weights, vision projectors, radiographs, landmark examples, gallery records and packaged runtimes are excluded. The manifests record filenames, provenance and SHA-256 digests. They do not download models. A fresh checkout supports code development and unit tests. Running inference requires separately obtained, authorized assets.

## Source layout

- [GeoVIRA_Web](GeoVIRA_Web/) contains the Flask API, HIH detectors, Auto-EV selector, RAGE inference, fusion adapter, both browser interfaces and tests.
- [GeoVIRA_Visual](GeoVIRA_Visual/) contains the encoder loader, fusion architectures, preprocessing and standalone inference scripts. Keep the two directories side by side.
- [macOS](macOS/), the top-level app.py and the ARM64 dependency lock describe the optional packaged launcher. The compiled app and its Python installation are excluded.
- [runtime/launchers](runtime/launchers/) contains example commands for local llama-server processes. MedGemma reads images, Qwen composes drafts and OpenMed is an optional reader. Angle inference runs independently of these services.

## Develop without weights

Use a separate Python 3.11 environment. From this directory, run the following commands with Node.js available for browser-script tests.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r GeoVIRA_Web/requirements.txt
cd GeoVIRA_Web
python -m unittest discover -s tests
node --test tests/report-check.test.js
```

## Restore local assets for inference

Obtain trusted files from the model or dataset custodian under the applicable access terms. Keep them outside Git. All paths below are relative to this directory.

| Local path | Required contents |
| --- | --- |
| GeoVIRA_Web/models/ | For both protocols, supply foot_detector.pt, foot_rage.pt, cobb_detector.pt and cobb_rage.pt matching [the web manifest](GeoVIRA_Web/model_manifest.json). |
| GeoVIRA_Web/examples/ and GeoVIRA_Web/data/ | Flask reads examples/catalog.json and data/selection.json at startup, even for uploads. Restore the corresponding approved images for gallery use and regression tests. |
| GeoVIRA_Visual/models/image_encoder/ | For visual fusion, restore config.yaml and medimageinsigt-v1.0.0.pt using the exact spelling in [the visual manifest](GeoVIRA_Visual/manifest.json). |
| GeoVIRA_Visual/models/{global,latent,aligned}/ | Place foot_seed_17.pt and cobb_seed_17.pt in each required interface directory. Full visual verification requires all 18 paired checkpoints and the Visual examples directory. |

From this directory, start the source server with `python GeoVIRA_Web/app.py --device cpu`. Open [the workbench](http://127.0.0.1:7860/workbench), [standalone viewer](http://127.0.0.1:7860/) or [model controls](http://127.0.0.1:7860/models). Keep the server on loopback.

Both viewers default to **Paper choice**, which selects Aligned for foot HVA and IMA and Latent for spine Cobb based on mean absolute error across three paired seeds in the WACV 2027 manuscript, Table 3. The app uses the seed 17 pair only. Choose RAGE for geometry alone. Global, Latent and Aligned use the same predicted geometry plus image features. POST /api/predict accepts image, task (foot or cobb) and interface (paper, rage, global, latent or aligned). Omitting interface preserves RAGE.

With the complete local assets restored, run these checks from this directory.

```sh
python GeoVIRA_Web/verify.py --inference
python GeoVIRA_Web/verify_fusion.py
python GeoVIRA_Visual/verify.py --inference
```

The gallery was selected for low RAGE error. Use it for regression checks only. This research application has no clinical authorization or de-identification guarantee. Keep studies, reports and local credentials out of version control. Retain the HIH and muP licenses and MedImageInsight attribution with the source.
