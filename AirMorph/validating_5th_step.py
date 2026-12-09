import os
import numpy as np
import SimpleITK as sitk

# ---------------------------------------------------------
# INPUTS
# ---------------------------------------------------------
case_dir = "/home/ids/gmargari-24/airway_project/airmorph_cases/AIIB23_binary_AIIB23_31_R"

patient = os.path.basename(case_dir)

parse_path = os.path.join(
    case_dir,
    f"{patient}_parse.nii.gz"
)

graph_cls_path = os.path.join(
    case_dir,
    f"{patient}_airway_graph_cls.npy"
)

# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------
output_path = os.path.join(
    case_dir,
    f"{patient}_transferred_seg.nii.gz"
)

# ---------------------------------------------------------
# LOAD parse.nii.gz
# ---------------------------------------------------------
parse_img = sitk.ReadImage(parse_path)
parse = sitk.GetArrayFromImage(parse_img)   # [D,H,W]

print("parse shape:", parse.shape)
print("number of branches:", int(parse.max()))

# ---------------------------------------------------------
# LOAD graph classifications
# ---------------------------------------------------------
graph_cls = np.load(graph_cls_path)

print("graph_cls shape:", graph_cls.shape)

y_lob = graph_cls[0]
y_seg = graph_cls[1]
y_sub = graph_cls[2]

print("number of graph nodes:", len(y_seg))

# ---------------------------------------------------------
# CHECK ALIGNMENT
# ---------------------------------------------------------
n_branches = int(parse.max())

if len(y_seg) != n_branches:
    raise ValueError(
        f"Mismatch: parse contains {n_branches} branches "
        f"but graph_cls contains {len(y_seg)} nodes."
    )

# ---------------------------------------------------------
# CREATE LOOK-UP TABLE
#
# parse voxel value:
#     0       = background
#     1       = branch 1
#     2       = branch 2
#     ...
#
# y_seg:
#     0..17   = AirMorph segment classes
#     18      = central/tracheal class
#
# AirMorph's official transform_pred_data() saves
# prediction + 1 into the image.
# ---------------------------------------------------------
lut = np.zeros(n_branches + 1, dtype=np.uint8)

lut[1:] = y_seg.astype(np.uint8) + 1

# ---------------------------------------------------------
# PAINT BRANCH LABELS BACK TO VOXELS
# ---------------------------------------------------------
transferred_seg = lut[parse.astype(np.int32)]

# ---------------------------------------------------------
# SAVE AS NIFTI
# ---------------------------------------------------------
output_img = sitk.GetImageFromArray(transferred_seg)
output_img.CopyInformation(parse_img)

sitk.WriteImage(output_img, output_path)

# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------
print()
print("Saved:")
print(output_path)

print()
print("Unique output labels:")
print(np.unique(transferred_seg))

print("Output shape:")
print(transferred_seg.shape)