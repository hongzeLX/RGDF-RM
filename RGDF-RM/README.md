# RGDF–RM: Randomized Generator–Directional Finite-Difference Residual Method


## 1. Install

Python 3.10+ and PyTorch with CUDA support are recommended. Use your existing CUDA-enabled PyTorch installation where possible.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests
bash scripts/run_smoke.sh
```
## 2. Obtain only the fixed Case I equation parameters

```bash
python -m rgdf_rm.cli prepare
```

- 20D: [`du-ouyang/ZO4PDE`](https://github.com/du-ouyang/ZO4PDE), pinned commit `441558ddb9da82731a54fdd3572c0875d6e58f0d`, files `scripts/fully_nonlinear/case1/gbm_2nodes_{w,v}_20d.pt`.
- 100D: [`DeepOptimalControl/DeepPicardIteration`](https://github.com/DeepOptimalControl/DeepPicardIteration), pinned commit `e8616c2f531c9f95299b246a13c1180b8f02822a`, files `scripts/fully_nonlinear/case_1/gbm_2nodes_{w,v}_100d.pt`.

If network access is unavailable, manually place the exact official files under `data/features/` with names `caseI_20d_w.pt`, `caseI_20d_v.pt`, `caseI_100d_w.pt`, and `caseI_100d_v.pt`, then verify them with:

```bash
python -m rgdf_rm.cli prepare --offline
```

Any incorrect or missing hash produces an explicit error. The public benchmark parameters are distinct from pretrained solver weights. No test labels enter the training loss.

## 3. Run one 10K experiment (not a paper reproduction)

```bash
python -m rgdf_rm.cli train --case CaseI --dim 100 --seed 2101 --device cuda:0
python -m rgdf_rm.cli train --case B1    --dim 20  --seed 2101 --device cuda:0
python -m rgdf_rm.cli train --case B2    --dim 100 --seed 2102 --device cuda:0
python -m rgdf_rm.cli train --case B3    --dim 100 --seed 2103 --device cuda:0
```

Each run is saved in `runs_10k/<Case>_d<dim>_seed<seed>/`, with `config.json`, progress, locally resumable training state, `final_raw.pt`, `final_ema.pt`, `result.json` and a `COMPLETE_10K` marker. **The primary 10K checkpoint is the final-step EMA; no best-checkpoint selection using test labels is performed.** A restarted incomplete run resumes only if its source/configuration/data hashes agree.

## 4. Run all 24 10K experiments

Sequentially on one GPU:

```bash
DEVICE=cuda:0 bash scripts/reproduce_all.sh
```

Or launch one simultaneous task per GPU (for a four-GPU server):

```bash
GPUS=0,1,2,3 bash scripts/reproduce_4gpu.sh
```

The scripts first verify official parameter files, prepare the frozen evaluation banks and run the CPU mathematical tests. Completed 10K tasks are skipped. To summarize finished results (including time in seconds):

```bash
python scripts/summarize.py --runs runs_10k --out runs_10k/rgdf_rm_10k_summary.csv
python scripts/report_times.py --runs runs_10k
# Optional: diagnostic comparison to the OLD 20K manuscript reference, NOT a paper reproduction:
python scripts/check_reference.py --runs runs_10k
```

`reference_results/rgdf_rm_24_paper_reference_rows.csv` contains **only RGDF–RM rows** extracted from the final manuscript's frozen result table. Relative errors are in **percent** there; the metrics stored in `result.json` are **dimensionless ratios**. Results are reported as three-seed mean ± **sample standard deviation**, not standard error.

## 5. Fixed 10K experimental hyperparameters

| Setting | 10K experiment value |
|---|---|
| Benchmarks | Case I, B1, B2, B3 |
| Dimensions | 20, 100 |
| Seeds | 2101, 2102, 2103 |
| State network | scalar, 3 hidden layers × 64 neurons, ELU |
| Terminal condition | hard: `u(t,x) = g(x) + (1-t) N_theta(t,x)` |
| Optimizer | Adam, 10,000 steps|
| Minibatch | 32 base states |
| Time step / spatial FD | `h=0.001`, `epsilon=0.2` |
| Per-branch Gaussian probes `M` | 128 on steps 1–4000, 256 on 4001–7000, 512 on 7001–10000 |
| Learning rates | `1e-3` (1–4000), `3e-4` (4001–7000), `1e-4` (7001–9000), `3e-5` (9001–10000) |
| EMA factor | 0.995, final EMA checkpoint |
| Time-state sampling | `t~U[0,1-h]`, `x|t~N(0,t I)` (reference-law sampling, mixture weight `pi=0`) |
| Case I nonlinear coordinate budget | 128 coordinate draws **in each independent Cross-Residual branch** |
| B1–B3 directional FD | exactly four **deterministic** directions, shared across both branches |
| Full Hessian AD | evaluation only, never training |


**License:** the authors must choose and add a license before public release. A suggested MIT template is in `LICENSE.template`; it is not a license grant until completed and adopted by the rights holders.
