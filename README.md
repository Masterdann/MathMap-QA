# MathMap-QA

**Mini pipeline** that builds a compact 3D semantic map from an RGB-D sequence, summarizes objects with centroids + covariance (GMM), and answers simple spatial queries (e.g. “Where is the chair?”) via a small graph.  
Designed as a compact, interview-friendly portfolio project — reproducible with Docker or a Python virtualenv.

---

## What it does (short)
- Build two point clouds from an RGB-D sequence and compute a rigid alignment (Procrustes / SVD).  
- Detect objects in 2D (Mask R-CNN), project detections into 3D and compute object centroids.  
- Fit a Gaussian Mixture Model (GMM) to object centroids (mean + covariance = compact token).  
- Build a weighted graph (nodes = objects + origin, edges = Euclidean distances) and answer queries via CLI (Dijkstra).

---

## Repo contents
- `alignment.py` — build clouds, ICP for initial correspondences, Procrustes/SVD alignment. Outputs `base.ply` and `target_aligned.ply`, prints RMS before/after.  
- `semantization.py` — runs 2D detection, projects bboxes to 3D, computes centroid list and GMM; saves `semantization.json`.  
- `spatial_cli.py` — simple CLI: `python spatial_cli.py <label>` → returns coordinates, shortest distance from origin and nearest object.  
- `download_data.py` — convenience script to download a sample TUM sequence.  
- `Dockerfile`, `requirements.txt` — reproducible environment.  
- `.gitignore` — excludes `data/`, caches, etc.

---

## Quick start (recommended: Docker)

From the repo root:

```bash
# build image
docker build -t mathmap-qa .

# download example data (TUM fr1/xyz)
docker run --rm -it -v "$(pwd)":/workspace mathmap-qa bash -c "python download_data.py"

# alignment (generates base.ply and target_aligned.ply)
docker run --rm -it -v "$(pwd)":/workspace mathmap-qa bash -c "python alignment.py"

# semantization (generates semantization.json)
docker run --rm -it -v "$(pwd)":/workspace mathmap-qa bash -c "python semantization.py"

# example spatial query (replace label with one present in semantization.json)
docker run --rm -it -v "$(pwd)":/workspace mathmap-qa bash -c "python spatial_cli.py 62"
