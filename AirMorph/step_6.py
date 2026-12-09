import os                                                   # path joins
import glob                                                 # iterate case folders
import sys                                                  # exit code for SLURM
import numpy as np                                          # array ops
import SimpleITK as sitk                                    # NIfTI read/write
import pycuda.autoinit                                      # must precede the AirMorph CUDA import
from data_process.data_save_cuda import transform_pred_data # branch labels -> voxelwise image

def save_itk(image, filename, origin, spacing, direction):
    """Write a numpy volume as NIfTI. Geometry args arrive in numpy order."""
    if not isinstance(origin, tuple):
        origin = tuple(reversed(origin if isinstance(origin, list) else origin.tolist()))
    if not isinstance(spacing, tuple):
        spacing = tuple(reversed(spacing if isinstance(spacing, list) else spacing.tolist()))
    if not isinstance(direction, tuple):
        direction = tuple(reversed(direction if isinstance(direction, list) else direction.tolist()))
    itkimage = sitk.GetImageFromArray(image, isVector=False)
    itkimage.SetSpacing(spacing)
    itkimage.SetOrigin(origin)
    itkimage.SetDirection(direction)
    sitk.WriteImage(itkimage, filename, True)               # True = compress

def load_itk_image(filename):
    """Read a NIfTI into a numpy volume plus its geometry, all in numpy order."""
    itkimage = sitk.ReadImage(filename)
    numpyImage = sitk.GetArrayFromImage(itkimage)           # [D,H,W]
    numpyOrigin = list(reversed(itkimage.GetOrigin()))
    numpySpacing = list(reversed(itkimage.GetSpacing()))
    numpyDirection = list(reversed(itkimage.GetDirection()))
    return numpyImage, numpyOrigin, numpySpacing, numpyDirection

OUT_ROOT = os.environ.get(
    "AIRMORPH_CASES",
    "/home/ids/gmargari-24/airway_project/airmorph_cases",
)

case_dirs = sorted(d for d in glob.glob(os.path.join(OUT_ROOT, "*")) if os.path.isdir(d))
print(f"Found {len(case_dirs)} cases in {OUT_ROOT}")

n_done = n_skipped = n_failed = 0

for case_dir in case_dirs:
    patient = os.path.basename(case_dir)
    lob_path = os.path.join(case_dir, f"{patient}_pred_lob.nii.gz")

    if os.path.exists(lob_path):                            # written last, so it means "complete"
        print(f"{patient}: already painted, skipping")
        n_skipped += 1
        continue

    try:
        parse, origin, spacing, direction = load_itk_image(
            os.path.join(case_dir, f"{patient}_parse.nii.gz"))       # already [D,H,W] from step 3
        node_idx = np.load(os.path.join(case_dir, f"{patient}_node_idx.npy"))
        y_lob, y_seg, _ = np.load(
            os.path.join(case_dir, f"{patient}_airway_graph_cls.npy"))   # same unpack as line 55

        img_seg = transform_pred_data(parse, node_idx, y_seg)   # writes label_pred[i]+1 into voxels
        img_lob = transform_pred_data(parse, node_idx, y_lob)

        save_itk(img_seg.astype(np.int32),                  # no .T: parse was already transposed in step 3
                 os.path.join(case_dir, f"{patient}_pred_seg.nii.gz"),
                 origin, spacing, direction)
        save_itk(img_lob.astype(np.int32),
                 lob_path, origin, spacing, direction)

        seg_vals = np.unique(img_seg[img_seg > 0]).astype(int)
        lob_vals = np.unique(img_lob[img_lob > 0]).astype(int)
        print(f"{patient}: seg image labels {seg_vals.min()}-{seg_vals.max()} "
              f"({len(seg_vals)} classes), lob image labels {sorted(lob_vals)}")
        n_done += 1

    except Exception as exc:
        print(f"{patient}: EXCEPTION - {type(exc).__name__}: {str(exc)[:200]}")
        n_failed += 1

print("---")
print(f"Painted {n_done}, skipped {n_skipped}, failed {n_failed}")
sys.exit(1 if n_failed else 0)