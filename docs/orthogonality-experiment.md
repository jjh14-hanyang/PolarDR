# Residual orthogonality experiment

The default `--orth_loss_objective rpo` preserves the paper implementation:
`max(0, cosine)` on positive and negative residuals after removing their
projection onto the detached PRE embedding. The experimental
`--orth_loss_objective squared_cosine` uses the square of that cosine instead.
The existing `--orth_loss_weight` scales either objective.

For Instant Video with TraceRec, run from `code/` after placing the input CSV
at `signed-dataset/Instant_Video/Instant_Video.csv`:

```bash
python polardr.py --dataset Instant_Video --baseline tracerec \
  --num_path_u 35 --num_path_i 50 --num_path_u_sample 100 \
  --num_path_i_sample 100 --seed 0 --gpu 0 --project \
  --orth_loss_weight 0.001 --orth_loss_objective rpo
```

Repeat the same command with `--orth_loss_weight 0` for a zero-weight run,
and with `--orth_loss_objective squared_cosine` and weight `0.001` for the
alternative. Keep the data, other parameters, seed and environment fixed.
The zero-weight run has not been verified to reproduce the paper's ablation.
Record MRR and NDCG@10, environment, and commands; no results are included
until experiments are run. The training script requires CUDA.

Run the CPU loss tests from the repository root in an environment with
PyTorch, NumPy, and tqdm installed:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

Do not commit datasets, logs, checkpoints, or generated caches. This branch
contains experimental code and must be reverted separately if the final code
must match the paper implementation.
