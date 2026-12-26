<p align="center">
  <img src="assets/banner.svg" alt="QANN — Neural Networks, End to End" width="100%">
</p>

# QANN

QANN is a web app for building image and text models. Upload a dataset, freeze a
preprocessed version, design a model, then train, evaluate and test it.

Training runs on the local CPU, or on a GPU machine (Colab, a notebook, your own
box) through the `qann` client library while the web app stays hosted on
Cloudflare.

## What you can build

| Task | Models | Upload |
|---|---|---|
| Image classification | Custom CNN, MLP, MobileNetV2, ResNet-18/34/50, DenseNet-121, VGG-16 | ZIP of split class folders: `train/<class>/*.png` |
| Image generation | GAN (DCGAN) | ZIP of images in any folder layout: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp` |
| Text classification | Custom RNN, BERT | CSV, TSV, TXT (`label<TAB>text`) or ZIP of class folders |
| Object detection | YOLO26 n/s/m/l/x | YOLO-format ZIP: `images/train` + `labels/train`, optional `data.yaml` |

## Workflow

1. Create a project and pick its task.
2. Upload a dataset that matches the task contract.
3. Freeze a dataset version with its preprocessing options.
4. Build a model in Model Studio, or pick a preset.
5. Train. Local mode runs it in the app; hosted mode gives you a job key and
   commands for the `qann` library.
6. Evaluate, test and run inference on new images or text.

Models and runs point at a frozen version. Later preprocessing changes never
change what an earlier run learned from.

## Run locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open <http://127.0.0.1:5000>. The app keeps its SQLite database and files in
`data/`.

## Run online

Use QANN directly at <https://qann.dev>. Train the models on Google Colab from
the run page; the site gives you the job and the commands to use.

## Project layout

```
app.py                   Flask app: pages, routes, job API
qann_app/
  datasets.py            dataset profiling and upload limits
  storage/               SQLite/D1 (db.py) and R2/files (cloud.py)
  specs/                 model, text, GAN and detection specs + detection graphs
  engines/               training and inference for CNN, GAN, text and YOLO
qann_core/               remote trainer and inference runner
qann/                    pip-installable client library and CLI
templates/, static/      UI
scripts/stage_worker.py  builds the Worker bundle in worker/
worker/                  Cloudflare Worker entry and generated files
schema.sql               database schema (SQLite and D1)
cloudflare.config.ts     Worker, D1, R2 and secret bindings
requirements.txt         local app and training packages
requirements-colab.txt   training packages for Colab and notebooks
```
