"""Step 3 - skeleton-based airway tree parsing over all AirMorph cases.
            The two SimpleITK helpers below are lifted verbatim from AirMorph's
            util/utils.py (lines 41-74). They are copied rather than imported because
            util/__init__.py wildcard-imports the whole package, which drags in torch,
            monai, kimimaro and seaborn - none of which this script uses.
"""

import os                                                  # path joins
import glob                                                # iterate case folders
import sys                                                 # exit code for SLURM
import numpy as np                                         # array ops
import SimpleITK as sitk                                   # NIfTI read/write
import pycuda.autoinit     
from data_process.tree_parse_skelbased import tree_parse   # skeleton -> branch tree

def save_itk(image, filename, origin, spacing, direction):
    """Write a numpy volume as NIfTI. Geometry args arrive in numpy order."""
    if not isinstance(origin, tuple):                      # sitk wants (x,y,z); numpy order is reversed
        origin = tuple(reversed(origin if isinstance(origin, list) else origin.tolist()))
    if not isinstance(spacing, tuple):                     # same reversal for spacing
        spacing = tuple(reversed(spacing if isinstance(spacing, list) else spacing.tolist()))
    if not isinstance(direction, tuple):                   # and for the 9-element direction cosines
        direction = tuple(reversed(direction if isinstance(direction, list) else direction.tolist()))
    itkimage = sitk.GetImageFromArray(image, isVector=False)
    itkimage.SetSpacing(spacing)
    itkimage.SetOrigin(origin)
    itkimage.SetDirection(direction)
    sitk.WriteImage(itkimage, filename, True)              # True = compress

def load_itk_image(filename):
    """Read a NIfTI into a numpy volume plus its geometry, all in numpy order."""
    itkimage = sitk.ReadImage(filename)
    numpyImage = sitk.GetArrayFromImage(itkimage)          # [D,H,W]
    numpyOrigin = list(reversed(itkimage.GetOrigin()))     # reversed so it matches the array axes
    numpySpacing = list(reversed(itkimage.GetSpacing()))
    numpyDirection = list(reversed(itkimage.GetDirection()))
    return numpyImage, numpyOrigin, numpySpacing, numpyDirection


OUT_ROOT = os.environ.get(                                 # overridable from the job script
    "AIRMORPH_CASES",
    "/home/ids/gmargari-24/airway_project/airmorph_cases",
)

case_dirs = sorted(                                        # skip stray files, keep only real case folders
    d for d in glob.glob(os.path.join(OUT_ROOT, "*"))
    if os.path.isdir(d)
)
print(f"Found {len(case_dirs)} cases in {OUT_ROOT}")

n_done = 0                                                 # newly parsed this run
n_skipped = 0                                              # already had a treeinfo
n_failed = 0                                               # crashed or produced nothing

for case_dir in case_dirs:
    patient = os.path.basename(case_dir)                   # folder name is the patient ID
    tree_path = os.path.join(case_dir, f"{patient}_treeinfo.npz")
    bin_path = os.path.join(case_dir, "airway_bin.nii.gz")
    skel_path = os.path.join(case_dir, "airway_skeleton.nii.gz")

    if os.path.exists(tree_path):                          # resume support: npz is written last, so it means "complete"
        print(f"{patient}: already parsed, skipping")
        n_skipped += 1
        continue

    if not os.path.exists(bin_path):                       # guard before load_itk_image, which would raise
        print(f"{patient}: missing airway_bin.nii.gz")
        n_failed += 1
        continue

    if not os.path.exists(skel_path):                      # same guard for the skeleton
        print(f"{patient}: missing airway_skeleton.nii.gz")
        n_failed += 1
        continue

    try:                                                   # one bad case must not end the whole job
        bin_airway, origin, spacing, direction = load_itk_image(bin_path)   # [D,H,W]
        skeleton, _, _, _ = load_itk_image(skel_path)      # same grid as the mask

        (
            parent_map,
            children_map,
            generation,
            trachea_ind,
            tree_parsing_skel,
            airway_parse,
        ) = tree_parse(bin_airway.copy(), skeleton.copy()) # transposes to [W,H,D] internally

        if tree_parsing_skel is None or airway_parse is None:   # tree_parse signals failure with None
            print(f"{patient}: TREE PARSING FAILED")
            n_failed += 1
            continue

        if tree_parsing_skel.max() == 0:                   # no labelled branches means nothing usable
            print(f"{patient}: EMPTY TREE PARSING")
            n_failed += 1
            continue

        save_itk(                                          # .T undoes tree_parse's internal transpose
            tree_parsing_skel.T.astype(np.int32),
            os.path.join(case_dir, f"{patient}_skel_parsing.nii.gz"),
            origin, spacing, direction,
        )

        save_itk(                                          # voxelwise branch parcellation, for tortuosity
            airway_parse.T.astype(np.int32),
            os.path.join(case_dir, f"{patient}_parse.nii.gz"),
            origin, spacing, direction,
        )

        np.savez_compressed(                               # written LAST so a crash never marks a case done
            tree_path,
            parent_map=parent_map,
            children_map=children_map,
            generation=generation,
            trachea_ind=trachea_ind,
        )

        n_branches = int(tree_parsing_skel.max())          # highest branch label = branch count
        gen_arr = np.asarray(generation)                   # tolerate a list coming back from tree_parse
        max_gen = int(gen_arr.max()) if gen_arr.size else -1   # -1 flags an empty generation array
        print(
            f"{patient}: {n_branches} branches, "
            f"max generation {max_gen}, trachea label {trachea_ind}"
        )
        n_done += 1

    except Exception as exc:                               # log one line and move on to the next patient
        print(f"{patient}: EXCEPTION - {type(exc).__name__}: {str(exc)[:200]}")   # [:200] trims nvcc's essay
        n_failed += 1

print("---")
print(f"Parsed {n_done}, skipped {n_skipped}, failed {n_failed}")
sys.exit(1 if n_failed else 0)                             # non-zero exit makes SLURM mark the job FAILED
