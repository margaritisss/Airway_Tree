"""Step 7 - AirMorph morphological signature over all cases.

Shard-aware: when launched from a SLURM array job, each task processes an
interleaved slice of the case list. Runs the full list when launched normally.
"""

import os                                                   # path joins and env vars
import glob                                                 # iterate case folders
import sys                                                  # exit code for SLURM
import numpy as np                                          # array ops
import pycuda.autoinit                                      # tortuosity compiles CUDA kernels
from features.airway_morph_features import AirwaySignMorphologicalFeatures   # all six metrics

OUT_ROOT = os.environ.get(
    "AIRMORPH_CASES",
    "/home/ids/gmargari-24/airway_project/airmorph_cases",
)

shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))    # 0 when run outside an array job
n_shards = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)) # 1 means "take everything"

all_dirs = sorted(d for d in glob.glob(os.path.join(OUT_ROOT, "*")) if os.path.isdir(d))
case_dirs = all_dirs[shard_id::n_shards]                    # stride, so slow cases spread across tasks
print(f"Shard {shard_id}/{n_shards}: {len(case_dirs)} of {len(all_dirs)} cases")

transform = AirwaySignMorphologicalFeatures()               # one instance, reused across cases

n_done = n_skipped = n_failed = 0

for case_dir in case_dirs:
    patient = os.path.basename(case_dir)
    out_path = os.path.join(case_dir, f"{patient}_morphological_features.npy")

    if os.path.exists(out_path):                            # resume support across resubmissions
        print(f"{patient}: already computed, skipping")
        n_skipped += 1
        continue

    try:
        transform({"patient": patient, "file_path": case_dir})   # writes the .npy itself, line 163

        feats = np.load(out_path)                           # 23 rows (5 lobes + 18 segments) x 6 metrics
        missing = int((feats == -1).all(axis=1).sum())       # rows where the label was absent
        print(f"{patient}: shape {feats.shape}, {missing} absent labels, "
              f"{int(np.isnan(feats).sum())} NaN")
        n_done += 1

    except Exception as exc:                                # one bad case must not end the shard
        print(f"{patient}: EXCEPTION - {type(exc).__name__}: {str(exc)[:200]}")
        n_failed += 1

print("---")
print(f"Shard {shard_id}: computed {n_done}, skipped {n_skipped}, failed {n_failed}")
sys.exit(1 if n_failed else 0)