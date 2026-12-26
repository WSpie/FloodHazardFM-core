# FloodHazardFM

Code for the manuscript *A reusable flood foundation model trained on public hazard simulations*.

Flood risk analysis needs several predictions: how far and how deep the water of a storm gets, how deep a design flood is in a place nobody has modeled, and which buildings file insurance claims. Each is usually modeled on its own, for one task and one region. FloodHazardFM computes one frozen description of every 140 m cell in Texas and reuses it for all of these tasks through small prediction heads.

## How it works

1. **Hazard simulations from public data.** One GPU solver for the shallow water equations runs on a 60 m grid of the whole state. Rain-driven floods use the NOAA Atlas 14 24-hour design storm. River floods use return-period flows fitted to the National Water Model retrospective. Running both for 10, 100 and 500 years gives six statewide maps of maximum depth.
2. **Encoder.** FloodHazard2Vec is a four-layer GraphSAGE network on the H3 level 10 grid. During pretraining it reconstructs masked terrain and land-cover inputs and predicts the six simulated depths. Map tiles that contain a test area supply no hazard label. The encoder is then frozen.
3. **Heads.** Gradient-boosted trees take the raw layers, the encoder output and AlphaEarth embeddings, plus the inputs of each task:
   - tasks 1 and 2, flood extent and depth in a storm (storm rainfall), one storm held out at a time;
   - task 3, return-period depth (design rainfall), one watershed held out at a time;
   - task 4, flood insurance claims (rainfall climate and building density), five spatial folds.
4. **Baselines and evaluation.** Published task-specific models are rerun on the same splits. Scores are computed per storm or watershed and compared with paired tests.

## Results

- Coast: first of six models for flood extent and for depth in unseen storms.
- Inland: second for both, behind a U-Net trained end to end.
- Unseen watersheds: best of the learned models for return-period depth.
- Claims: first, ahead of a tabular foundation model.
- The simulated hazard labels help most where no local label exists.

## Names used in the code

The scripts keep the working names of the project.

| In the code | In the paper |
|---|---|
| `Flood2Vec`, `F2V` | FloodHazard2Vec, the encoder |
| arm `A3` | the main encoder, pretrained with the six simulated maps |
| arm `A0` | the control encoder, pretrained on masked inputs only |
| line 1, 2, 3, 4 (`l1` to `l4`) | task 1, 2, 3, 4 |
| Macro | the static description of a cell (raw layers, encoder output, AlphaEarth) |
| Micro | the inputs of a task (storm rainfall, design rainfall, rainfall climate) |
| package | one watershed of the River Basin Flood Studies |

## Files

Hazard simulations:

| File | Purpose |
|---|---|
| `utils/rog.py` | Rain-on-grid simulation of the design storm on the GPU, pluvial maps |
| `utils/nwm_amax.py` | Annual maximum flow and return-period flow for every National Water Model reach |
| `utils/flu2d.py` | River floods with the same solver, fluvial maps, and the six-map label table |

Inputs and encoder:

| File | Purpose |
|---|---|
| `utils/preprocess.py`, `utils/graph.py` | Study cells, static layers, storm rainfall, the six-neighbor graph |
| `utils/ae_fetch.py`, `utils/line4_ae.py` | AlphaEarth embeddings per cell, for the study areas and for a sample of claims cells |
| `utils/pretrain.py` | Statewide tables, the GraphSAGE encoder and masked pretraining |
| `utils/pretrain_clean.py` | Pretraining of the encoders used in the paper, with the hold-out of test areas |

Heads:

| File | Purpose |
|---|---|
| `utils/micro.py`, `utils/models.py`, `utils/f2duel.py`, `utils/newproto.py` | Storm pool, splits, head settings and the leave-one-storm-out protocol |
| `utils/tune_l12.py`, `utils/predsave_l12.py` | Tasks 1 and 2: equal-budget search, then refit and save predictions per cell |
| `utils/line3_rp.py`, `utils/clean_heads.py`, `analysis/l3v2.py` | Task 3: label table and leave-one-watershed-out head |
| `analysis/build_label_v2.py`, `utils/predsave_l4v2.py` | Task 4: claims label and head |
| `utils/abl_heads.py` | Heads of all four tasks for each encoder variant |

Baselines:

| File | Purpose |
|---|---|
| `utils/base_rf.py`, `utils/base_ziya.py` | Published random forest and XGBoost models, tasks 1 and 2 |
| `utils/unet_l12.py`, `utils/unethex_l12.py`, `utils/unet30_l12.py` | Published U-Nets, on cell means and on 30 m rasters |
| `utils/base_l3_ae.py`, `utils/fsm_l3.py` | Task 3: tree models with the same inputs as our head, and Fill-Spill-Merge |
| `utils/base_tabpfn_l4v2.py`, `utils/base_mobley_l4v2.py`, `utils/base_rf_l4v2.py` | Task 4: TabPFN and random forests |

Evaluation:

| File | Purpose |
|---|---|
| `analysis/m3_fixed.py`, `analysis/s1_cut.py`, `analysis/paired.py` | Metrics per task, extent from predicted depth, paired tests |
| `analysis/contrib_stats_hex.py` | What the encoder and the hazard labels add |
| `utils/shap_heads.py`, `utils/shap_heads_l4v2.py` | Feature attribution and linear probes |
| `analysis/label_agree.py` | Agreement of the simulated maps with engineering-model depth |
| `analysis/trainonly_drop.py`, `analysis/trainonly_ana.py` | Value of the two storms used only for training |

`config.yaml` lists the settings used in the paper.

## Usage

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, or set `FLOODHAZARDFM_ROOT` to the folder that holds the inputs and results (`src/`, `img/`, `diag/`). Paths to the static layers and to AlphaEarth appear in the scripts as `/path/to/...` and must point to your own copies. Run the scripts from the repository root as modules:

```bash
python -m utils.rog run 0 1                      # pluvial simulation, all tiles (K N splits the tiles over N workers)
python -m utils.rog mosaic
python -m utils.nwm_amax amax                    # annual maximum flow per reach
python -m utils.nwm_amax fit                     # return-period flows
python -m utils.flu2d run 0 1                    # fluvial simulation
python -m utils.flu2d mosaic
python -m utils.flu2d npz                        # six-map label table
python -m utils.pretrain_clean A3 0              # main encoder, seed 0
python -m utils.pretrain_clean A0 0              # control encoder
python -m utils.tune_l12 <model> <group> search  # tasks 1 and 2, then "final"
python -m utils.predsave_l12 <model> <group>
python -m utils.abl_heads l4 A3                  # task 4 head
python analysis/m3_fixed.py
```

Each script states its stages and outputs in its header. The scripts are a cleaned copy of the research code: lab storage paths were replaced by placeholders, and the cleaned copy has not been run end to end.

## Data

This repository holds code only. The static layers, the simulated hazard maps, the encoder weights and the predictions are large and are not included. The flood depth labels come from the Texas General Land Office River Basin Flood Studies, and the address-level insurance claims are private. Data are available upon request. Please open an issue.

## Citation

Citation details will be added when the paper is published.

## License

The code is released under the MIT License. See `LICENSE`.
