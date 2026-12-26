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
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. The app keeps its SQLite database and files in
`data/`.

## Run online

1. Open <https://qann.dev>.
2. Sign in with your Google account.
3. Create a project and build a model.
4. Train the model and run inference on Google Colab. The run page gives you
the job and the commands to use.

## Project layout

```
app.py                    Flask app: pages, routes, job API
qann_app/
  accounts.py             Google sign-in helpers
  datasets.py             dataset profiling and upload limits
  storage/
    db.py                 SQLite/D1 database helpers
    cloud.py              R2/file storage helpers
  specs/                  model, text, GAN and detection specs + detection graphs
  engines/                training and inference for CNN, GAN, text and YOLO
qann_core/                remote trainer, inference runner and API client
qann/                     pip-installable client library and CLI
  client.py               API client
  train.py                remote train command
  serve.py                remote inference server
  local.py                offline app download
  __main__.py             CLI entry point
templates/                Jinja HTML templates
static/
  css/                    page styles
  js/                     page scripts
  fonts/                  web fonts
scripts/
  stage_worker.py         builds the Worker bundle in worker/
worker/                   Cloudflare Worker entry and generated files
schema.sql                database schema (SQLite and D1)
cloudflare.config.ts      Worker, D1, R2 and secret bindings
pyproject.toml            Python package metadata
requirements.txt          local app and training packages
requirements-colab.txt    training packages for Colab and notebooks
package.json              Node scripts for the Cloudflare Worker
data/                     local database and uploaded files (created at run time)
runs/                     saved model runs (created at run time)
```
