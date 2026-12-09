import os                                                   # path joins
import glob                                                 # iterate case folders
import sys                                                  # exit code for SLURM
import numpy as np                                          # array ops
import SimpleITK as sitk                                    # NIfTI read

def load_itk_image(filename):
    """Read a NIfTI into a numpy volume plus its geometry, all in numpy order."""
    itkimage = sitk.ReadImage(filename)
    numpyImage = sitk.GetArrayFromImage(itkimage)           # [D,H,W]
    numpyOrigin = list(reversed(itkimage.GetOrigin()))
    numpySpacing = list(reversed(itkimage.GetSpacing()))
    numpyDirection = list(reversed(itkimage.GetDirection()))
    return numpyImage, numpyOrigin, numpySpacing, numpyDirection

IPGN2SEG = np.full(20, 18, dtype=np.int64)                  # default 18 = trachea, outside NUM_SEG_CLS
IPGN2SEG[1:11] = np.arange(8, 18)                           # IPGN 1-10 (RB1-RB10) -> AirMorph seg 8-17
IPGN2SEG[11:19] = np.arange(0, 8)                           # IPGN 11-18 (LB1+2..LB10) -> AirMorph seg 0-7
IPGN2SEG[19] = 18                                           # IPGN 19 extra-pulmonary -> trachea class

SEG2LOB = np.zeros(19, dtype=np.int64)                      # 0=trachea,1=LUL,2=LLL,3=RUL,4=RML,5=RLL
SEG2LOB[0:4] = 1                                            # LB1+2,LB3,LB4,LB5 -> left upper (lingula is LUL)
SEG2LOB[4:8] = 2                                            # LB6,LB8,LB9,LB10 -> left lower
SEG2LOB[8:11] = 3                                           # RB1,RB2,RB3 -> right upper
SEG2LOB[11:13] = 4                                          # RB4,RB5 -> right middle
SEG2LOB[13:18] = 5                                          # RB6..RB10 -> right lower
SEG2LOB[18] = 0                                             # trachea class -> lobe 0, excluded from lobar loop

OUT_ROOT = os.environ.get(
    "AIRMORPH_CASES",
    "/home/ids/gmargari-24/airway_project/airmorph_cases",
)

case_dirs = sorted(d for d in glob.glob(os.path.join(OUT_ROOT, "*")) if os.path.isdir(d))
print(f"Found {len(case_dirs)} cases in {OUT_ROOT}")

n_done = n_failed = n_misaligned = 0

for case_dir in case_dirs:
    patient = os.path.basename(case_dir)
    cls_path = os.path.join(case_dir, f"{patient}_airway_graph_cls.npy")

    try:
        parse, _, _, _ = load_itk_image(
            os.path.join(case_dir, f"{patient}_parse.nii.gz"))       # branch labels, drives tortuosity rows
        skel_parse, _, _, _ = load_itk_image(
            os.path.join(case_dir, f"{patient}_skel_parsing.nii.gz"))  # drives radii row order
        ipgn, _, _, _ = load_itk_image(
            os.path.join(case_dir, f"{patient}_ipgn_label.nii.gz"))  # IPGN labels 1..19
        node_idx = np.load(os.path.join(case_dir, f"{patient}_node_idx.npy"))

        n_branches = int(parse.max())
        skel_labels = np.unique(skel_parse)                 # radii.py L23-24 uses exactly this
        skel_labels = skel_labels[skel_labels > 0]

        # AirMorph masks radii and tor_branch with y_seg directly, so all three index
        # spaces must coincide. It never checks this; a mismatch is an IndexError later.
        problems = []
        if not np.array_equal(skel_labels, np.arange(1, len(skel_labels) + 1)):
            problems.append("skel_parsing labels not contiguous")
        if int(skel_parse.max()) != n_branches:
            problems.append(f"skel_parse.max {int(skel_parse.max())} != parse.max {n_branches}")
        if not np.array_equal(node_idx, np.arange(n_branches)):
            missing = np.setdiff1d(np.arange(n_branches), node_idx) + 1     # 1-based branch labels
            problems.append(f"{len(missing)} branches filtered: {missing[:10]}")

        if problems:                                        # report the cause, don't write a bad file
            print(f"{patient}: MISALIGNED - {'; '.join(problems)}")
            n_misaligned += 1
            continue

        fg = parse > 0                                      # vote only inside parcellated branches
        flat_branch = parse[fg].astype(np.int64)            # branch label per foreground voxel
        flat_ipgn = ipgn[fg].astype(np.int64)               # IPGN label per foreground voxel

        votes = np.zeros((n_branches + 1, 20), dtype=np.int64)   # [branch, ipgn_label] tally
        np.add.at(votes, (flat_branch, flat_ipgn), 1)       # scatter-add, one increment per voxel
        votes[:, 0] = 0                                     # IPGN 0 is background, never a winner

        winner = votes[1:].argmax(axis=1)                   # row i -> most common IPGN label of branch i+1
        unlabelled = votes[1:].sum(axis=1) == 0             # branches with no labelled voxels
        winner[unlabelled] = 19                             # fall back to extra-pulmonary

        y_seg = IPGN2SEG[winner]                            # row i corresponds to branch label i+1
        y_lob = SEG2LOB[y_seg]                              # lobe follows from the segment
        y_sub = np.full_like(y_seg, -1)                     # unavailable, not class 0; line 55 discards it

        np.save(cls_path, np.stack([y_lob, y_seg, y_sub]))  # order must be lob, seg, sub

        margin = votes[1:].max(axis=1) / np.maximum(votes[1:].sum(axis=1), 1)   # winner's vote share
        print(f"{patient}: {n_branches} branches, {int(unlabelled.sum())} unlabelled, "
              f"{len(np.unique(y_seg))} distinct segments, "
              f"{int((y_seg == 18).sum())} central, "
              f"{int((margin < 0.6).sum())} weak votes")
        n_done += 1

    except Exception as exc:
        print(f"{patient}: EXCEPTION - {type(exc).__name__}: {str(exc)[:200]}")
        n_failed += 1

print("---")
print(f"Labelled {n_done}, misaligned {n_misaligned}, failed {n_failed}")
sys.exit(1 if (n_failed or n_misaligned) else 0)