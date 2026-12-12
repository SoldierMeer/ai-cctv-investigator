# AI CCTV Investigator

Natural-language person search across recorded CCTV footage and live camera feeds using **YOLOv8 + ByteTrack**, a fine-tuned **CLIP ViT-B/16 + IRRA 4-Stripe** cross-modal encoder, and **FAISS HNSW** vector retrieval, served through a **FastAPI** backend and **Next.js** dashboard.

---

## Overview

Security operators often spend hours scrubbing video archives manually, while face recognition degrades on surveillance footage due to elevated camera angles, motion blur, low resolution, or turned/covered faces.

**AI CCTV Investigator** enables free-text queries (such as *"person wearing a maroon hoodie and dark jeans carrying a black backpack"*) to retrieve matching 3-second person tracklets in **under 100 ms** on average and jump directly to the relevant timestamp in the video player.

---

## Pipeline Architecture

1. **Detection & 3-Second Tracklets (`apps/vision-pipeline`)**
   - Detects and tracks people across video frames using **YOLOv8** and **ByteTrack**.
   - Segments trajectories into **3.0-second tracklets** and retains the **top 3 sharpest crops** per tracklet (scored by sharpness and bounding-box area).
2. **CLIP ViT-B/16 + IRRA 4-Stripe Head (`apps/dl-core`)**
   - Encodes person crops and text descriptions into a shared **512-D** embedding space.
   - Partitions visual patch features across **4 horizontal stripes** (**Head, Torso, Legs, Bag/Accessories**), averages across the top crops, and L2-normalizes the resulting embedding.
   - Trained with **InfoNCE + Similarity Distribution Matching (SDM)** loss ($\tau = 0.02$, $\lambda_{\text{sdm}} = 1.0$) using differential learning rates (`1e-4` for the stripe head, `1e-5` for the top unfrozen visual/text blocks).
3. **Fast Vector Indexing (`FAISS HNSW`)**
   - Indexes L2-normalized 512-D embeddings with `M = 32` (inner product / cosine similarity) alongside tracklet metadata (`video_id`, camera ID, `start_sec`, `end_sec`, and crop paths).
4. **API & Dashboard (`apps/api-server`, `apps/web-dashboard`)**
   - **FastAPI** exposes search (`/api/v1/search`), batch/live ingestion endpoints, and **HTTP 206** byte-range video streaming.
   - **Next.js** provides natural-language search, result inspection, timestamped clip playback, and live camera controls.

---

## Evaluation Results (RSTPReid)

| Model | Rank-1 (R1) | Rank-5 (R5) | Rank-10 (R10) | mAP |
| :--- | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP (`ViT-B/16`) | 12.15% | 21.30% | 26.35% | 8.78% |
| **CLIP + IRRA 4-Stripe (Fine-Tuned)** | **37.10%** | **54.75%** | **62.70%** | **26.40%** |

- **End-to-End Search Latency:** **< 100 ms** average (query encoding + FAISS HNSW lookup + API response).

---

## Repository Structure

```text
ai-cctv-investigator/
├── apps/
│   ├── api-server/        # FastAPI application (app/main.py, app/routers/, app/core/)
│   ├── dl-core/           # CLIP backbone, IRRA 4-stripe head, InfoNCE+SDM training, evaluation
│   ├── vision-pipeline/   # YOLOv8 + ByteTrack tracklet extraction, batch ingestion, live daemon
│   └── web-dashboard/     # Next.js frontend UI and video playback HUD
├── packages/
│   └── shared-contracts/  # Shared Python / TypeScript schemas and contracts
└── data/
    ├── benchmarks/        # CUHK-PEDES, ICFG-PEDES, RSTPReid datasets (local / symlinks)
    ├── raw_videos/        # Input surveillance / campus MP4 clips
    └── tracklets/         # Extracted crops, tracklet_manifest.json, and FAISS index files
```

---

## Setup & Usage

### 1. Environment & Dependencies

Create and activate a Python virtual environment, then install Python and frontend dependencies:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r apps/api-server/requirements.txt
pip install -r apps/vision-pipeline/requirements.txt
pip install -r apps/dl-core/requirements.txt

cd apps/web-dashboard && npm install && cd ../..
```

### 2. Model Checkpoint

Place your trained checkpoint at:

```text
apps/dl-core/checkpoints/irra_stripe_best.pt
```

*(Training and evaluation on CUHK-PEDES and RSTPReid can also be run via the Colab training notebook in `apps/dl-core`.)*

### 3. Batch Video Ingestion

Place `.mp4` videos inside `data/raw_videos/` and run batch ingestion to extract tracklets, compute embeddings, and build the FAISS index:

```bash
python apps/vision-pipeline/src/batch_ingest.py \
  --video-dir data/raw_videos \
  --checkpoint apps/dl-core/checkpoints/irra_stripe_best.pt
```

### 4. Start Backend & Frontend

**Start FastAPI (`port 8000`):**

```bash
cd apps/api-server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Start Next.js (`port 3000`):**

```bash
cd apps/web-dashboard
npm run dev
```

Open `http://localhost:3000` in your browser to search tracklets, play matching segments, or control live camera ingestion.

---

## Limitations & Future Work

- **Occlusions & Low-Light/IR:** Dense crowds can partially occlude lower-body stripes within a 3-second window, and monochrome infrared feeds lack RGB color cues.
- **Next Steps:** Temporal cross-frame tracklet aggregation, multi-camera floorplan transit tracking, and ONNX Runtime / TensorRT export for faster edge inference.