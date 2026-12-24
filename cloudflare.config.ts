// Cloudflare CLI (`cf`) configuration for QANN.
//
//   npm install                 # cf + wrangler (the build tool cf calls)
//   .venv/bin/python scripts/stage_worker.py
//   cf deploy                   # builds worker/ and deploys the Worker "qann"
//
// The entrypoint lives in worker/ so Wrangler bundles only the Worker files
// (worker/ is generated from the repo root by scripts/stage_worker.py).

import { bindings, defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "qann",
    // Python Worker entry; training runs through the `qann` library, not in the Worker.
    entrypoint: "./worker/worker.py",
    compatibilityDate: "2026-12-08",
    compatibilityFlags: ["python_workers"],
    // Custom domain for production traffic (qann.dev).
    domains: ["qann.dev"],
    env: {
      // D1 database. Schema: schema.sql (applied once, see schema.sql).
      DB: bindings.d1({ name: "qann-db" }),
      // R2 bucket for dataset uploads, frozen versions and run checkpoints.
      FILES: bindings.r2({ name: "qann-files" }),
      // Flask session key. Set it once:  cf workers secrets put SESSION_SECRET
      SESSION_SECRET: bindings.secret(),
      // "colab" = hosted mode: start training creates a job for the `qann` library.
      QANN_TRAIN_BACKEND: bindings.text("colab"),
      // Canonical public URL used in generated install and API commands.
      QANN_PUBLIC_URL: bindings.text("https://qann.dev"),
    },
  },
});
