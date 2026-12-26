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

## Accounts (Continue with Google)

Sign-in uses Google OAuth 2.0 directly; there is no password to store. The
landing page is public. Every other page needs an account, and each account
sees only its own projects. Projects made before accounts existed go to the
first account that signs in.

Local runs read the Google web client from `.env` (gitignored):

```bash
GOOGLE_CLIENT_ID=639471072670-11g5mo18lqt141bav516s79aqqk8akli.apps.googleusercontent.com
GOOGLE_CLIENT_SECRET=<client secret from Google Cloud>
```

In Google Cloud, add the exact callback URLs to the web client:
`http://127.0.0.1:5000/auth/google/callback`, `http://localhost:5000/auth/google/callback`
and `https://qann.dev/auth/google/callback`. While the OAuth app is in
Testing, add each test Google address under Google Auth Platform → Audience →
Test users.

## Train on Colab or another GPU machine

Install the client from your QANN site:

```bash
pip install "https://<site>/qann.zip"
```

Then use the job id and key shown on the run page:

```bash
python -m qann train --api https://<site> --job <id> --key <key>
python -m qann serve --api https://<site> --job <id> --key <key>
python -m qann app   --api https://<site> --job <id> --key <key> --dest qann-local
```

- `train` claims the job, downloads the dataset and trainer, trains, and sends
  the metrics back. The checkpoint stays on that machine.
- `serve` answers the site's inference requests with that local checkpoint. Run
  it in the same folder that ran `train`.
- `app` downloads `app.py`, its modules and all your data into `--dest`, so you
  can run QANN offline. Add `--run` to start it.

The library also works from Python: `qann.train(...)`, `qann.serve(...)`,
`qann.app(...)`. `--api`, `--job` and `--key` fall back to `QANN_API_URL`,
`QANN_JOB_ID` and `QANN_JOB_KEY`. Trainer sources are cached in `~/.cache/qann`
(override with `QANN_CACHE`).

## Host on Cloudflare

The Worker runs the same Flask app with `QANN_STORAGE=cloud` and
`QANN_TRAIN_BACKEND=colab` (set in `cloudflare.config.ts`). It needs a D1
database and an R2 bucket. Production is served on <https://qann.dev>.

```bash
npm install
cf d1 execute qann-db --file schema.sql
cf workers secrets put SESSION_SECRET
cf workers secrets put GOOGLE_CLIENT_SECRET
.venv/bin/python scripts/stage_worker.py
cf deploy
```

`scripts/stage_worker.py` rebuilds `worker/` (app modules, embedded templates
and static files, vendored pure-Python packages) before each deploy.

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
