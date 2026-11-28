# GNN Based Particle Tracking and Momentum Reconstruction

This project reconstructs charged-particle tracks from simulated TrackML detector hits and estimates their transverse momentum. It compares a pairwise MLP with a GraphSAGE edge classifier. The Streamlit app runs GraphSAGE on uploaded barrel-sector graphs and displays candidate trajectories in 3D with an estimated transverse momentum for each selected candidate.

## Overview

| Item | Description |
|---|---|
| Domain | Deep learning for scientific data: graph-based particle-track reconstruction |
| Problem | Group detector hits that belong to the same particle and estimate each track's transverse momentum |
| Input | `barrel_hits.csv` and six sector graphs (`sector_0.npz` to `sector_5.npz`) from one event |
| Expected output | Candidate tracks with hit count, a 3D trajectory, and an estimated transverse momentum |

## Dataset and split

The project uses events 1000–1004 from the [TrackML Particle Tracking Challenge](https://www.kaggle.com/competitions/trackml-particle-identification/data). Only barrel hits are used. Each event is divided into six 60° angular sectors with 10° overlap, yielding 30 graphs across all five events. Candidate generation uses an azimuthal slope cut of 0.0025, a longitudinal intercept cut of 100 mm, and a maximum layer gap of 2. These cuts are applied before edge scoring. Truth labels supervise edge classification and are used to evaluate reconstructed tracks.

| Split | Events | Purpose |
|---|---|---|
| Training | 1000–1002 | Fit model weights |
| Validation | 1003 | Select edge checkpoints and reconstruction settings |
| Evaluation | 1004 | Original test and revised evaluation on the same event |

**Why this data fits the task.** TrackML provides simulated hits and truth associations. These associations let us label candidate edges and compare reconstructed tracks with simulated particle trajectories. The data is downloaded automatically with `python src/data_download.py` (see section 1); no dataset is committed to this repository.

## Project layout

| Path | Contents |
|---|---|
| `src/` | Data fetching, event extraction, graph construction, tensor conversion, and geometry and evaluation utilities |
| `app/main.py` | Streamlit geometry baseline, saved GraphSAGE example, and live GraphSAGE prediction |
| `notebooks/` | Kaggle training, validation, evaluation, and MLflow logging notebook |
| `Dockerfile.trackml` | CPU runtime used to serve the Streamlit app |
| `mlruns/` | Exported MLflow training records |
| `screenshots/` | Docker prediction and MLflow screenshots |
| `data/` | Downloaded and generated data, created locally |

## 1. Set up the environment and prepare data

Run these commands in PowerShell from the repository root. Install Python 3.12 and Docker Desktop with Linux containers. The Kaggle CLI is needed when the sample archive is missing. Sign in to Kaggle and obtain access to the competition data before downloading.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install kaggle numpy pandas scipy plotly streamlit mlflow==2.22.0
& $python .\src\data_download.py
if ($LASTEXITCODE -ne 0) { throw "TrackML download or archive validation failed" }
& $python .\src\extract_training_events.py
if ($LASTEXITCODE -ne 0) { throw "TrackML event extraction failed" }
```

The downloader requests only `train_sample.zip` and saves it to `data/raw/`. It reuses an existing archive after checking for the required files. The extractor writes the hits, truth, and particle CSVs for the five events to `data/working/`.

Build event 1004 first if you only want the upload demo:

```powershell
& $python .\src\prepare_full_barrel.py --event 1004
if ($LASTEXITCODE -ne 0) { throw "Barrel preparation failed" }
& $python .\src\build_full_barrel_graphs.py --event 1004
if ($LASTEXITCODE -ne 0) { throw "Graph construction failed" }
& $python .\src\convert_graphs_to_tensors.py --event 1004
if ($LASTEXITCODE -ne 0) { throw "Tensor conversion failed" }
```

For training and evaluation, run the same three commands for each of events 1000–1003. Each completed event folder under `data/kaggle_dataset/` contains `barrel_hits.csv` and six `sector_*.npz` files, along with evaluation inputs. Keep `data/` and private credentials outside version control. Generate the optional `app/demo_tracks_revised.csv` locally.

For the Kaggle workflow, run `python src/package_kaggle_dataset.py` after converting all five events. The script packages the existing `data/kaggle_dataset/` output for use as a Kaggle input. Keep the generated package and event files local.

For a local Python installation, `requirements.txt` records project dependencies. The PowerShell install step above lists the packages needed for data preparation and MLflow. Use the Docker build in section 3 for the CPU inference environment, which also installs PyTorch and PyTorch Geometric.

## 2. Train and evaluate in Kaggle

1. Import the final TrackML notebook from `notebooks/` into Kaggle and choose a GPU runtime. Use Kaggle’s PyTorch build and install compatible PyTorch Geometric plus MLflow `2.22.0` if needed. The checked-in training setup expects CUDA. Docker inference uses CPU-only PyTorch.
2. Attach the prepared graphs as a Kaggle input. In the setup cell, replace the original author-specific `DATA_ROOT` with your own mounted Kaggle input path. Point it to the directory containing the five `event000001000` through `event000001004` folders. Confirm that each folder has six graphs and the notebook sees 30 graphs in total.
3. Execute the setup, architecture, training, and validation definitions. Run the tracked MLP and GraphSAGE training cells for 30 and 100 epochs respectively. Both use Adam, learning rate `0.001`, batch size `8192`, seed `42`, and up to five random negatives per positive.
   | Hyperparameter | Value | Why |
   |---|---|---|
   | Optimizer / learning rate | Adam, `0.001` | Standard setting for both models |
   | Batch size | `8192` | Large edge batches on a GPU |
   | Epochs | MLP `30`, GraphSAGE `100` | GraphSAGE converged more slowly (Figure below) |
   | Negatives per positive | up to `5`, random | Most candidate edges are false, so negatives are subsampled |
   | Seed | `42` | Repeatable runs |

4. Load the selected checkpoints for inference. For validation and revised event-1004 evaluation, run the reconstruction and momentum cells with threshold `0.80`, triplet tolerances `0.0001` and `0.05`, `top_k=2`, and at least three hits per component. The revised builder passes the supported edges directly into connected components.
5. Run the notebook in this order when rebuilding outputs: setup and data loader → model and training definitions → checkpoint load or training → prediction and reconstruction definitions → revised event-1004 tracking evaluation → momentum evaluation → demo export. If your export contains exploratory function redefinitions, use the definitions associated with the revised evaluation and keep the explicit settings in step 4. Save the successful evaluation outputs before exporting the notebook.
6. Export the CSV summaries and the `mlruns/` directory. Export revised GraphSAGE tracks with the columns `track_id,layer_index,r,x,y,z` as `demo_tracks_revised.csv` if you want to enable the saved-example mode.

The deployed app and the event-1004 results below use the original three-event GraphSAGE checkpoint. The original checkpoint reached **34.33%** validation edge F1. The later MLflow rerun used the same training configuration and reached **34.27%**, with a separate checkpoint.

## 3. Run Docker and upload an event

Place the original `best_gnn_3events.pt` in `app/` for the reported setup. If you only have the later tracked checkpoint, you can use its weights for a separate live demo. Copy the tracked artifact to the filename the app expects:

```powershell
if (-not (Test-Path .\app\best_gnn_3events.pt)) {
    $tracked = Get-ChildItem .\mlruns -Recurse -File -Filter "best_gnn_3events_tracked.pt" |
        Select-Object -First 1
    if (-not $tracked) { throw "Export the GraphSAGE checkpoint from the Kaggle training run first." }
    Copy-Item $tracked.FullName .\app\best_gnn_3events.pt
}
```

With Docker Desktop running, execute these commands from the project root. The image mounts the checkout read-only to access the app and its local inputs.

```powershell
Get-Content -Raw .\Dockerfile.trackml | docker build -t trackml-viewer -
if ($LASTEXITCODE -ne 0) { throw "Docker build failed" }
docker run --rm --name trackml-viewer -p 127.0.0.1:8502:8501 --mount "type=bind,source=$($PWD.Path),target=/project,readonly" trackml-viewer
```

Open [localhost:8502](http://localhost:8502) and choose **GraphSAGE upload and predict**. Upload `barrel_hits.csv` and `sector_0.npz` through `sector_5.npz` from the same event, then click **Reconstruct tracks**. Select a candidate to inspect its 3D trajectory, hit count, and estimated transverse momentum. The app uses the graph features and hit coordinates for prediction. The explicit inference settings are cutoff `0.80`, azimuthal slope tolerance `0.0001`, longitudinal slope tolerance `0.05`, and `top_k=2`.

**GraphSAGE example · Event 1004** requires `app/demo_tracks_revised.csv`. **Geometry baseline · Event 1000** is a legacy prototype and is optional for a fresh-clone demo. It uses precomputed `data/processed/graph_nodes.csv`, `data/processed/baseline_tracks.csv`, and `outputs/baseline_track_metrics.csv`. Live GraphSAGE prediction can run with just the checkpoint and the seven upload files.

With the original checkpoint and the event files used in the verified Docker demo, event 1004 produced **3,300 candidate tracks**. Exact agreement with a fresh reconstruction depends on using the same graph inputs and checkpoint.

![Docker upload and prediction result](screenshots/docker_app_running.png)

## 4. Inspect tracked runs

Start MLflow in a separate PowerShell window from the repository root:

```powershell
$store = ([System.Uri]((Resolve-Path .\mlruns).Path)).AbsoluteUri
.\.venv\Scripts\mlflow.exe ui --backend-store-uri $store --port 5000
```

Open [localhost:5000](http://localhost:5000) and select **TrackML particle tracking**. Filter using `metrics.best_val_edge_f1 >= 0` to show both completed runs. Each run logs:

- **Parameters:** model, epochs, batch size, learning rate, optimizer, seed, negative-sampling method and ratio, training events, validation event.
- **Metrics (per epoch):** `train_loss`, `val_edge_precision`, `val_edge_recall`, `val_edge_f1`, `val_edge_threshold`, plus `best_val_edge_f1`. Validation edge F1 is the model-selection metric.
- **Artifacts:** the training-history CSV and the best checkpoint.

The `mlruns/` folder is committed on purpose and must not be added to `.gitignore`. The exported run metadata may still point to `file:///kaggle/working/...`; if the local Artifacts tab cannot open a file, read the bundled copy directly. Exported artifacts are available under the individual run's `artifacts/` directory inside `mlruns/`.

| Tracked run | Epochs | Best validation edge F1 | Runtime |
|---|---:|---:|---:|
| `mlp_3events_tracked` | 30 | 34.69% | 3.37 min |
| `gnn_3events_tracked` | 100 | 34.27% | 11.59 min |

The MLP run has the highest validation edge F1, but the gap to GraphSAGE is 0.42 points, so both models were carried forward to track-level evaluation. The app serves the original GraphSAGE checkpoint.

![MLflow completed training runs](screenshots/mlflow_runs.png)

![Training loss and validation edge F1 per epoch](screenshots/training_curves.png)

## Results

An eligible particle has at least three barrel hits. A successful track has at least three hits and meets both the 75% purity and 75% completeness thresholds. At most one successful track is counted per true particle. Tracking efficiency divides those matches by the eligible true-particle count. The unmatched-track fraction includes incomplete fragments and mixed candidates.

| Event 1004 metric | Original MLP | Revised MLP | Original GraphSAGE | Revised GraphSAGE |
|---|---:|---:|---:|---:|
| Successful matches out of 7,221 | 643 | 1,129 | 634 | 1,089 |
| Tracking efficiency | 8.90% | 15.63% | 8.78% | 15.08% |
| Mean track purity | 80.41% | 78.72% | 80.51% | 80.46% |
| Mean track completeness | 39.80% | 65.43% | 39.81% | 64.24% |
| Unmatched-track fraction | 89.15% | 65.94% | 89.02% | 67.00% |

The revised builder kept geometric triplet filtering, removed greedy edge selection, and raised the score cutoff from `0.75` to `0.80` using validation event 1003. On event 1003, cutoff `0.80` gave the fewest components over 30 hits among tested settings that retained at least 90% of the matches at `0.75` and at least 75% mean purity for both models. Event 1004 had already been evaluated when the pipeline was revised, so the second comparison is a revised evaluation on the same event.

On the **855 particles recovered by both revised pipelines**, the MLP and GraphSAGE had median relative transverse-momentum errors of **2.25%** and **2.36%**. Their mean absolute errors were **0.0746** and **0.0709 GeV/c**, respectively. The estimates use a transverse circle fit and a 2 T solenoidal field assumption. These errors describe successfully matched tracks.

**Interpretation.** Edge-level F1 stayed near 34% for both models, so telling true from false connections is hard when most candidate edges are false. Removing greedy edge selection substantially increased validation matches for both models. On revised event 1004, MLP recovered 1,129 particles and GraphSAGE recovered 1,089, a difference of 40 matches.

## Course techniques and where they appear

| Technique | Where used |
|---|---|
| Data preprocessing and graph construction | `src/prepare_full_barrel.py`, `src/build_full_barrel_graphs.py`, `src/convert_graphs_to_tensors.py` |
| Feature scaling; event-wise train/validation/evaluation split | Notebook setup and data loader |
| Supervised learning with imbalanced labels (negative sampling) | Notebook training cells |
| Neural baseline (MLP) and graph neural network (GraphSAGE) | Notebook model definitions |
| Validation-based checkpoint and threshold selection | Notebook validation cells |
| Physics-based estimation (circle fit) | `src/circle_fit.py`, `src/reconstruct_momentum.py` |
| Evaluation and error analysis | `src/evaluate_tracks.py`, notebook evaluation cells |
| MLflow experiment tracking | Notebook tracked training cells, `mlruns/` |
| Dockerized Streamlit prediction app | `Dockerfile.trackml`, `app/main.py` |

## Limitations and future improvements

**Limitations and failure cases.** The tested hard-negative MLP reached **23.22%** validation edge F1, compared with **34.69%** for the original MLP, and recovered **654** particles at **65.11%** mean purity at its best tested track setting. Both revised pipelines recovered about 15% of eligible particles on event 1004. Some connected components merge several plausible trajectories; the largest revised GraphSAGE component contained 135 hits, and a momentum value shown for such a candidate describes its fitted hit geometry, not necessarily one true particle. Momentum is estimated with a transverse circle fit and a uniform 2 T field assumption, and it ignores material effects and fit uncertainty. The experiment uses five barrel-region events and one evaluation event. The tested hard-negative MLP configuration reduced validation edge F1 and track recovery, so it was excluded from the deployed pipeline.

**Possible improvements.** Resolve ambiguous branches using trajectory consistency; evaluate the frozen settings on additional events; report recovery against true momentum and hit count to see where the pipeline fails.

## Final report

The completed report follows the SICIP template and is included in the repository root as [SICIP_Nazifa_Alam_1000128863.pdf](SICIP_Nazifa_Alam_1000128863.pdf).
