# AutoVision Inspect

**Vehicle damage diagnostics and visual quality assessment with YOLOv8n.**

AutoVision Inspect is an image-inference application for identifying visible
vehicle damage. It uses a fine-tuned YOLOv8n object-detection model to return
defect labels, confidence scores, and image-pixel bounding boxes. A Flask web
UI displays the original and annotated images; a JSON API supports integration
with downstream applications.

> Predictions are visual indicators, not a complete vehicle inspection or a
> substitute for a qualified repair estimate.

## Features

- Flask web interface and versioned REST endpoint.
- Upload validation for supported image formats, file size, and decoded pixel
  count; EXIF orientation is applied before inference.
- YOLO model loaded once at startup, with serialized access to the shared
  model instance.
- Annotated JPEG output, class IDs/names, confidence, and `xyxy` bounding boxes.
- Liveness and readiness endpoints for service orchestration.
- Optional Ollama-generated mechanic guidance; disabled unless configured.
- YOLOv8n fine-tuning CLI for a user-provided YOLO-format dataset.
- Docker image and Kubernetes Deployment, Service, and optional CPU HPA.

## Architecture

1. The browser or API client submits an image as multipart form data.
2. The service validates and decodes the image in memory (uploads are not
   persisted).
3. Ultralytics YOLO runs detection using the configured model and threshold.
4. The response includes detections and a base64-encoded annotated JPEG.
5. The web UI renders the labels, confidence scores, and pixel coordinates.

## Project layout

```text
.
├── app.py                 # Flask UI, inference pipeline, and REST endpoints
├── train.py               # YOLOv8n fine-tuning CLI
├── best.pt                # Fine-tuned model used by default
├── requirements.txt       # Exact top-level dependency versions
├── requirements.lock      # Resolved dependencies with hashes
├── templates/
│   └── index.html
├── tests/
│   └── test_app.py
├── Dockerfile
└── k8s/
    ├── deployment.yaml
    ├── hpa.yaml
    ├── network-policy.yaml
    └── kustomization.yaml
```

## Requirements

- Python 3.11 or newer and a supported PyTorch/Ultralytics build.
- The fine-tuned `best.pt` checkpoint in the project root. Set `MODEL_PATH`
  to use another checkpoint.
- CPU inference by default. An accelerator can be selected with
  `MODEL_DEVICE` when its PyTorch runtime is installed and available.

## Local setup

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.lock
python app.py
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python app.py
```

Open `http://localhost:5000`.

### Optional mechanic guidance

Inference does not require Ollama. To enable the optional guidance feature,
install and start Ollama, pull a model, and set `OLLAMA_MODEL` before starting
the app:

```powershell
ollama pull tinyllama
$env:OLLAMA_MODEL = "tinyllama"
python app.py
```

Guidance is best-effort and should not be treated as a definitive repair plan.

## REST API

`POST /api/v1/detect` accepts `multipart/form-data` with a `file` field.
`POST /detect` remains available as a compatibility alias.

Example request:

```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -F "file=@vehicle.jpg"
```

Example response:

```json
{
  "success": true,
  "detections": [
    {
      "class_id": 9,
      "class": "Door-Dent",
      "confidence": 0.91,
      "bbox": [120, 80, 340, 260]
    }
  ],
  "damage_types": ["Door-Dent"],
  "mechanic_advice": "Review the detected damage with a qualified technician.",
  "image_data": "<base64-encoded annotated JPEG>"
}
```

`bbox` uses `[x_min, y_min, x_max, y_max]` coordinates in input-image pixels.
Successful responses contain `success`, `detections`, `damage_types`,
`mechanic_advice`, and `image_data`.

| HTTP status | Meaning |
| --- | --- |
| `200` | Inference completed |
| `400` | Missing, unsupported, corrupt, or oversized image |
| `413` | HTTP request exceeded the configured request limit |
| `500` | Inference failed; details are logged server-side |

Health endpoints:

- `GET /health/live` — process liveness.
- `GET /health/ready` — model loaded and ready to serve.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `best.pt` beside `app.py` | YOLO checkpoint |
| `MODEL_DEVICE` | `cpu` | Ultralytics device selector |
| `MODEL_CONFIDENCE` | `0.25` | Detection confidence threshold, from 0 to 1 |
| `MODEL_IMAGE_SIZE` | `640` | Inference image size |
| `MODEL_MAX_DETECTIONS` | `100` | Maximum detections per image |
| `MAX_IMAGE_BYTES` | `10485760` | Maximum upload size in bytes |
| `MAX_IMAGE_PIXELS` | `20000000` | Maximum decoded image pixel count |
| `MODEL_SHA256` | unset locally | Expected SHA-256 digest of model weights |
| `API_USERNAME` | unset locally | Enables HTTP Basic authentication |
| `API_PASSWORD` | unset locally | Basic-auth password, at least 16 characters |
| `PORT` | `5000` | Port when running `python app.py` |
| `OLLAMA_MODEL` | unset | Enables optional Ollama guidance |
| `YOLO_AUTOINSTALL` | `false` in app | Controls Ultralytics runtime auto-install |

Supported uploads are JPEG, PNG, and BMP. Requests are processed in memory;
no uploaded images are written to the `uploads/` directory.

## Fine-tuning YOLOv8n

Provide a dataset YAML with labeled train and validation images in Ultralytics
YOLO format. For example:

```yaml
path: ./vehicle-damage-dataset
train: images/train
val: images/val
names:
  0: Door-Dent
  1: Bumper-Scratch
```

Run fine-tuning:

```powershell
python train.py --data path\to\dataset.yaml --epochs 100 --imgsz 640 --device 0
```

`--device cpu` is the default; use `0` for the first supported GPU. Other
options include `--base-model`, `--batch`, `--workers`, `--project`, `--name`,
and `--seed`. Results are stored under
`runs/detect/vehicle-damage/weights/best.pt`; the existing root `best.pt` is
not overwritten. Set `MODEL_PATH` to the new checkpoint when serving it.

This repository does not include training data or annotation tooling. Evaluate
the resulting model against a held-out dataset and review class-wise precision
and recall before using predictions operationally. When replacing `best.pt`,
recalculate its SHA-256 and update the Docker build argument and
`MODEL_SHA256` in the Kubernetes Deployment.

## Docker

Build and run the inference image:

```powershell
docker build -t autovision-inspect:1.0.0 .
docker run --rm --env-file .env -p 5000:5000 autovision-inspect:1.0.0
```

For local authenticated runs, create an untracked `.env` file containing
only `API_USERNAME` and a randomly generated `API_PASSWORD`; for `python app.py`
set both variables in the shell.

The image packages the root `best.pt`, runs CPU inference by default, uses
Waitress as a non-root user, verifies the checkpoint SHA-256 at build and
startup, and defines a readiness health check. The Python base image is
digest-pinned and dependencies are hash-locked. Protect the image and registry
if the model weights are private.

## Kubernetes

Build the image and make it available to the target cluster. For remote
clusters, push it to a registry and update the `image` value in
`k8s/deployment.yaml`. Apply the Kustomize directory:

```powershell
kubectl create secret generic vision-diagnostics-auth --from-env-file=.env
kubectl apply -k k8s/
kubectl get deployments,services,hpa
```

Create the `.env` file through a secret manager or another secure channel; it
must contain only `API_USERNAME` and `API_PASSWORD`. Do not commit credentials.
The app requires Basic credentials in Kubernetes, while health endpoints
remain unauthenticated for probes. For production, replace the example image
tag with your registry image's immutable digest.

The Deployment provides probes, resource bounds, a read-only root filesystem,
a non-root UID, and a writable temporary volume. The NetworkPolicy allows
ingress from pods in the same namespace and DNS egress only. Add narrowly
scoped rules for an ingress controller or Ollama if needed, and adjust DNS
labels for your cluster. The optional HPA scales from one to five replicas and
requires a Metrics Server. The Service is internal (`ClusterIP`); use TLS,
authentication, and rate limiting at any external gateway.

## Tests

Run the API and image-validation tests:

```powershell
python -m unittest discover -s tests -v
```

## Security and production notes

- Only load trusted YOLO checkpoint files; model checkpoints may contain
  serialized objects. Set `MODEL_SHA256` to enforce the expected checkpoint
  digest. The container and Kubernetes manifest pin the current `best.pt`.
- Local development leaves authentication disabled unless both
  `API_USERNAME` and `API_PASSWORD` are set. Kubernetes requires both through
  a Secret; use HTTPS at any external gateway.
- `requirements.txt` pins top-level versions; install from
  `requirements.lock` with `--require-hashes` for repeatable builds.
- Regenerate the lock after dependency changes with
  `pip-compile --generate-hashes --output-file requirements.lock requirements.txt`.
- The repository does not include representative evaluation data, measured
  model metrics, or a dataset; those are required to validate diagnostic
  quality for a real deployment.
- The default CPU resource values are starting points. Measure model memory,
  throughput, and latency on the target cluster and adjust before scaling.
