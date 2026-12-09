import os                                                  # path joins
import glob                                                # iterate case folders
import sys                                                 # exit code for SLURM
import numpy as np                                         # array ops
import SimpleITK as sitk                                   # NIfTI read
import pycuda.autoinit                                     # must precede the AirMorph CUDA import
from data_process.feature_cuda import feature_extraction_cuda   # branch-wise geometric features

def load_itk_image(filename):
    """Read a NIfTI into a numpy volume plus its geometry, all in numpy order."""
    itkimage = sitk.ReadImage(filename)
    numpyImage = sitk.GetArrayFromImage(itkimage)          # [D,H,W]
    numpyOrigin = list(reversed(itkimage.GetOrigin()))     # reversed so it matches the array axes
    numpySpacing = list(reversed(itkimage.GetSpacing()))
    numpyDirection = list(reversed(itkimage.GetDirection()))
    return numpyImage, numpyOrigin, numpySpacing, numpyDirection

OUT_ROOT = os.environ.get(
    "AIRMORPH_CASES",
    "/home/ids/gmargari-24/airway_project/airmorph_cases",
)

case_dirs = sorted(d for d in glob.glob(os.path.join(OUT_ROOT, "*")) if os.path.isdir(d))
print(f"Found {len(case_dirs)} cases in {OUT_ROOT}")

n_done = n_skipped = n_failed = 0                           # per-run counters for the summary line

for case_dir in case_dirs:
    patient = os.path.basename(case_dir)
    feat_path = os.path.join(case_dir, f"{patient}_airway_feature_cls.npy")
    graph_path = os.path.join(case_dir, f"{patient}_airway_graph.npy")
    nodeidx_path = os.path.join(case_dir, f"{patient}_node_idx.npy")

    if os.path.exists(nodeidx_path):                        # written last, so it means "complete"
        print(f"{patient}: already featurised, skipping")
        n_skipped += 1
        continue

    try:
        skel_parse, origin, spacing, direction = load_itk_image(
            os.path.join(case_dir, f"{patient}_skel_parsing.nii.gz"))    # [D,H,W] as written in step 3
        ipgn, _, _, _ = load_itk_image(
            os.path.join(case_dir, f"{patient}_ipgn_label.nii.gz"))      # your 1-19 segment labels

        tree = np.load(os.path.join(case_dir, f"{patient}_treeinfo.npz"))
        parent_map = tree["parent_map"]                     # [num, num] adjacency from step 3
        children_map = tree["children_map"]
        generation = tree["generation"]
        trachea_ind = int(tree["trachea_ind"])

        lung_lr = np.zeros_like(ipgn, dtype=np.uint8)       # stand-in for lunglobe.nii.gz
        lung_lr[(ipgn >= 1) & (ipgn <= 10)] = 1             # IPGN 1-10 sit in the right lung
        lung_lr[(ipgn >= 11) & (ipgn <= 18)] = 2            # IPGN 11-18 sit in the left lung
        if not (lung_lr == 1).any() or not (lung_lr == 2).any():
            print(f"{patient}: LR MASK EMPTY ON ONE SIDE")  # find_bb_3D would return garbage
            n_failed += 1
            continue

        skel_for_feature = skel_parse.T.copy()[::-1, ::-1, ::-1]    # .T back to [W,H,D], then classifier's flip
        lobe_for_feature = lung_lr.copy().T[::-1, ::-1, ::-1]       # exactly what line 49 does to `lobe`

        data_final, edge, edge_feature, node_idx, _ = feature_extraction_cuda(
            skel_for_feature, spacing[::-1], lobe_for_feature,      # spacing[::-1] -> x,y,z as line 52
            parent_map, children_map, generation, trachea_ind)

        edge_graph = edge[:, edge_feature > 0]              # keep real parent-child edges only, line 55

        np.save(feat_path, data_final)                     # -> x in the morphological stage
        np.save(graph_path, edge_graph)                    # -> edge in the morphological stage
        np.save(nodeidx_path, node_idx)                    # not saved by the repo; step 5 needs it

        print(f"{patient}: {data_final.shape[0]} nodes x {data_final.shape[1]} features, "
              f"{edge_graph.shape[1]} edges, {int(skel_parse.max()) - node_idx.shape[0]} branches filtered")
        n_done += 1

    except Exception as exc:
        print(f"{patient}: EXCEPTION - {type(exc).__name__}: {str(exc)[:200]}")
        n_failed += 1

print("---")
print(f"Featurised {n_done}, skipped {n_skipped}, failed {n_failed}")
sys.exit(1 if n_failed else 0)