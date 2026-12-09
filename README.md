<h1 align="center">Unsupervised clustering of 3D airway trees</h1>

<p align="center">
  Learning shape representations of 419 pulmonary airway trees and grouping them with and without spatial alignment
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="ANTsPy" src="https://img.shields.io/badge/ANTsPy-1F6FEB">
  <a href="report/"><img alt="Report in LaTeX" src="https://img.shields.io/badge/report-LaTeX-008080?logo=latex&logoColor=white"></a>
</p>

<p align="center">
  <img src="docs/images/hero_aiib23.png" alt="Expert airway segmentation from AIIB23 next to its DeepSDF reconstruction" width="92%">
</p>
<p align="center">
  <sub>An airway tree from the AIIB23 dataset and its reconstruction by the implicit model from a 256-dimensional latent code.</sub>
</p>

Internship of George Margaritis (M2, Institut Polytechnique de Paris) in the IMAGES team of LTCI at Télécom Paris, supervised by Prof. Elsa Angelini, 2025-2026. The full report is in [`report/`](report/).

The shape of the bronchial tree varies from one person to another and is altered by chronic lung diseases such as COPD and pulmonary fibrosis. Most CT airway biomarkers reduce the tree to a few predefined numbers. This project compares complete 3D trees instead: a deep model encodes every tree as a latent code, the codes are clustered without labels, and the clusters are described with anatomical shape descriptors. It also measures how aligning the trees to a common template beforehand changes the groups.

## Main results

- An implicit neural representation (a DeepSDF auto-decoder trained with a geometric signed-distance loss) encodes each tree in 256 numbers and reconstructs it with a mean Dice of 85.4%, a tree-length detected rate of 94.2% and a branch detected rate of 99.1%. Voxel-based variational, deterministic and sparse autoencoders all overfitted and reconstructed unseen trees poorly.
- Without registration, K-means splits the latent codes into three compact, balanced clusters of 140, 107 and 172 trees. The same layout appears in kernel PCA, t-SNE and UMAP, and agglomerative clustering agrees with it. The clusters differ mostly in tortuosity and ectasia (η² = 0.21 and 0.20), the only large effects in the study.
- After affine registration to a population template, the clusters overlap in every projection and follow the overall size and branching complexity of the trees (largest η² = 0.13, for length). Agglomerative clustering puts 325 of the 419 trees in a single cluster.
- Alignment therefore changes which anatomical properties the latent space encodes. Cluster membership explains at most about 20% of the variance of any single descriptor, so the codes appear to capture shape information beyond these hand-crafted measures. Until they are linked to clinical data, the clusters are candidate airway phenotypes.

## How it works

```mermaid
flowchart LR
    %% input: expert segmentations from two public CT challenges
    data["419 expert airway segmentations<br/>ATM'22 + AIIB23"]
    %% every tree is used in two versions
    unreg["Original trees"]
    reg["Affinely registered trees<br/>(SyGN template from 8 trees)"]
    %% one implicit model is trained per version
    sdf["DeepSDF auto-decoder<br/>256-d latent code per tree"]
    %% analysis of the latent codes
    clus["Clustering<br/>K-means, Ward agglomerative"]
    proj["Visualization<br/>kernel PCA, t-SNE, UMAP"]
    %% interpretation, never used as clustering input
    labels["Anatomical labels<br/>pretrained IPGN"]
    desc["Shape descriptors<br/>AirwaySignature + tree counts"]
    stats["Cluster profiles<br/>effect sizes η²"]

    data --> unreg --> sdf
    data --> reg --> sdf
    sdf --> clus --> proj
    clus --> stats
    data --> labels --> desc --> stats
```

1. The input is 419 ground-truth airway segmentations from two public chest CT challenges. ATM'22 gathers scans from several sites, with subjects ranging from healthy volunteers to patients with severe pulmonary disease; AIIB23 is dedicated to fibrotic lung disease.
2. A population template is built from eight trees (four per dataset) by symmetric groupwise normalization (SyGN) in ANTsPy. Every tree is then registered to it with a multi-resolution affine transform driven by Mattes mutual information, so each tree exists in an original and a registered version.
3. For each version, a DeepSDF auto-decoder learns one 256-dimensional code per tree together with an 8 × 512 MLP that predicts the signed distance to the airway wall. The loss of Zhang et al. (2024) supervises the SDF values, suppresses spurious surfaces in empty space, aligns the SDF gradient with the surface normals and enforces the Eikonal constraint. Training ran for 5,000 epochs on one NVIDIA A100.
4. A pretrained Implicit Point-Graph Network (IPGN) assigns every airway voxel to one of 18 segmental classes or to the extra-pulmonary airways. Each tree is then described by the six AirwaySignature descriptors of AirMorph (stenosis, ectasia, tortuosity, length, divergence, complexity), its number of branches and its deepest generation.
5. K-means (K = 3, chosen by the silhouette coefficient) and Ward agglomerative clustering (K = 4, elbow criterion) run on the full 256-dimensional codes. The projections serve only for visualization, and the clusters are compared through effect sizes (η²) and standardized differences of the descriptors.

## Results

### Reconstructing airway trees

| Model | Input | Outcome |
|---|---|---|
| Variational autoencoder, 128³ and 256³ voxels | Voxel grid | Good on training trees. Unseen trees lose branches and connectivity and show blob-like structures, even with data augmentation, dropout and weight decay. |
| Deterministic and sparse-encoder autoencoders | Voxel grid | Same failure on unseen trees |
| DeepSDF auto-decoder with the geometric SDF loss | Signed distance samples | Smooth, connected trees; its latent codes are used for clustering |

Reconstruction quality of the DeepSDF model (mean ± standard deviation):

| NM-V ↓ | NM-E ↓ | NM-F ↓ | TD (%) ↑ | BD (%) ↑ | Dice (%) ↑ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.0 ± 0.0 | 4.6 ± 6.6 | 235.3 ± 170.5 | 94.23 ± 3.23 | 99.11 ± 1.38 | 85.42 ± 2.23 |

NM-V, NM-E and NM-F count non-manifold vertices, edges and faces on the mesh extracted at 512³; lower values mean a smoother, better connected surface. TD and BD are the tree-length and branch detected rates of the ATM'22 benchmark, and Dice is computed on the original CT grid. The main and intermediate bronchi are reconstructed without breaks, while the smallest terminal branches are sometimes simplified or missing.

<p align="center">
  <img src="docs/images/reconstruction_atm22.png" alt="Expert segmentation from ATM'22 next to its DeepSDF reconstruction" width="80%">
</p>

The normal consistency term of the loss was needed for smooth surfaces. Trained on the SDF values alone, the model captured the branching pattern but produced blocky branches with step-like facets and spikes on the thinner bronchi:

<p align="center">
  <img src="docs/images/normal_term_ablation.png" alt="The same airway tree reconstructed without and with the normal consistency term" width="80%">
</p>

### Clustering with and without registration

<p align="center">
  <img src="docs/images/umap_unregistered_vs_registered.png" alt="UMAP of the latent codes colored by K-means cluster, without and with registration" width="100%">
</p>
<p align="center">
  <sub>Latent codes projected with UMAP and colored by K-means cluster (K = 3). Cluster numbers do not correspond between the two panels, and the UMAP axes have no physical meaning. Kernel PCA and t-SNE give the same picture.</sub>
</p>

| | Without registration | With affine registration |
|---|---|---|
| K-means, K = 3 | 140 / 107 / 172 trees, compact and consistent across projections | 151 / 200 / 68 trees, heavy overlap |
| Ward agglomerative, K = 4 | 187 / 112 / 68 / 52 trees | 325 / 74 / 13 / 7 trees |
| Best-separating descriptors (η²) | Tortuosity 0.206, ectasia 0.195 | Length 0.130, complexity 0.107 |
| What the clusters follow | Airway geometry (bending and dilation) as well as size | Overall size and branching complexity |

### What separates the clusters

| Rank | Without registration | η² | With registration | η² |
|:---:|---|:---:|---|:---:|
| 1 | Tortuosity | **0.206** | Length | 0.130 |
| 2 | Ectasia | **0.195** | Complexity | 0.107 |
| 3 | Length | 0.107 | Divergence | 0.095 |
| 4 | Complexity | 0.061 | Number of branches | 0.078 |
| 5 | Divergence | 0.056 | Ectasia | 0.074 |
| 6 | Number of branches | 0.029 | Deepest generation | 0.030 |
| 7 | Stenosis | 0.027 | Tortuosity | 0.023 |
| 8 | Deepest generation | 0.012 | Stenosis | 0.022 |

<sub>η² is the share of a descriptor's variance explained by K-means cluster membership. Bold marks a large effect (η² ≥ 0.14, following Cohen's rule of thumb).</sub>

Without registration, the cluster of 107 trees has clearly lower tortuosity (d = -0.77) and ectasia (d = -0.70) and shorter airways (d = -0.47), while its number of branches is exactly average. The cluster of 172 trees groups larger and more complex trees with higher ectasia (d = +0.41). A similar group of large, complex trees also appears after registration (151 trees, length d = +0.45). Here d is the gap between a cluster mean and the mean of all 419 trees, in units of their standard deviation; for tortuosity and ectasia, the cluster means lie about 1.1 standard deviations apart.

<p align="center">
  <img src="docs/images/ectasia_segment_vs_lobe.png" alt="Ectasia descriptor shown on an anatomically labeled airway tree, per segment and per lobe" width="85%">
</p>
<p align="center">
  <sub>AirwaySignature ectasia of one airway tree, computed per segmental class (left) and per lobe (right).</sub>
</p>

<details>
<summary>UMAP of the unregistered codes colored by each descriptor</summary>
<br>
<img src="report/figures/clustering/umap_2D_8metrics.png" alt="UMAP of the unregistered latent codes colored by eight shape descriptors">

The latent space is organized mainly by tree size and branching. Length, number of branches, deepest generation, complexity and divergence are all low along one edge of the embedding, where the smaller and simpler trees lie. Ectasia changes gradually across the whole map and may act as a second axis, while tortuosity and stenosis show no clear pattern. No single descriptor explains the dense central region.
</details>

## Limitations and next steps

- The template is a first version. It was built from eight randomly chosen trees, inherits the voxel grid of the first input volume, and uses mutual information instead of the cross-correlation of the original SyGN method. A larger, balanced set of trees would give a more representative reference.
- The clusters have not yet been cross-tabulated with dataset, scanner or pathology. Acquisition and patient positioning could contribute to the unregistered clusters; the higher ectasia of one cluster, for example, could reflect the traction bronchiectasis of fibrotic lungs. The stability of the partitions should also be measured, for example with the adjusted Rand index.
- No clinical variable is linked to the clusters yet. The AIIB23 mortality labels allow a first test, and cohorts with spirometry would allow a study of COPD.
- Comparing rigid, similarity and affine registration would show which part of the transform removes the structure of the latent space.
- The IPGN labels were checked only qualitatively. Annotating a small subset by hand would measure their accuracy on these data.

## Repository layout

| Path | Contents |
|---|---|
| [`Registration/`](Registration/) | Template construction (SyGN) and affine registration with ANTsPy, conversion of segmentations to meshes |
| [`Dgci/`](Dgci/) | Code of the DGCI model (Zhang et al., 2024), source of the SDF loss; `normalized_SDF_points/` holds the C++ mesh preprocessing used to sample surface points and SDF values |
| [`DeepSDF/`](DeepSDF/) | DeepSDF adapted to airway trees: loss in `deep_sdf/dgci_loss.py`, experiment settings in `examples/all` (original trees) and `examples/all_reg` (registered trees) |
| [`Encoding/`](Encoding/), [`VAEsselSparse/`](VAEsselSparse/) | Voxel models: variational, deterministic and sparse-encoder autoencoders, clDice loss, Optuna searches |
| [`Labeling/`](Labeling/) | IPGN anatomical labeling (Xie et al., 2025), used with the released weights |
| [`AirMorph/`](AirMorph/) | AirMorph and its AirwaySignature descriptors (Zhang et al., 2025) |
| [`tree_skeleton/`](tree_skeleton/) | Number of branches and deepest generation of each tree |
| [`clustering/`](clustering/) | Clustering, projection and descriptor notebooks, and `build_explorer.py`, which builds an offline HTML explorer of the projections |
| [`jobs/`](jobs/) | SLURM scripts used on the GPU cluster |
| [`report/`](report/) | LaTeX source of the internship report |
| [`docs/`](docs/) | README images and the script that builds them |
| `main.ipynb`, `evaluation_metrics.ipynb`, `phenotype_discovery.ipynb` | Registration and meshing runs, non-manifold mesh metrics, early clustering experiments |

## Running the code

The code was written for the Télécom Paris GPU cluster (SLURM, Python 3.11, CUDA 12). Scripts and job files contain absolute paths to the data, which have to be changed before anything is run. The datasets are not included in this repository; ATM'22 and AIIB23 are distributed by their challenge organizers.

| Stage | Entry point | SLURM job |
|---|---|---|
| Population template | `Registration/run_groupwise_parallel_registration.py` | `jobs/job_groupwise_parallel_registration.sh` |
| Affine registration | `Registration/run_affine_registration_parallel.py` | `jobs/job_affine_registration_parallel.sh` |
| Meshes from segmentations | `Registration/run_mesh.py` | `jobs/job_nifti_to_mesh.sh` |
| Surface and SDF samples | `Dgci/normalized_SDF_points/run_batch.sh` | `Dgci/normalized_SDF_points/submit_batch.sbatch` |
| Implicit model training | `DeepSDF/train_deep_sdf.py` | `DeepSDF/train_DeepSDF.sh` |
| Reconstruction and evaluation | `DeepSDF/reconstruct.py`, `DeepSDF/evaluate.py`, `evaluation_metrics.ipynb` | |
| Anatomical labels | `Labeling/reconstruction_inference.py` | |
| Shape descriptors | `AirMorph/airwaysign_pipeline.py`, `tree_skeleton/tree_stats_pipeline.py` | `jobs/branch_stats.sh` |
| Clustering and figures | `clustering/*.ipynb` | |

The README images are built from the report figures:

```bash
python docs/make_readme_figures.py  # writes docs/images/ from report/figures/
```

## Acknowledgements and references

This work was supervised by Prof. Elsa Angelini in the IMAGES team of LTCI, Télécom Paris. The code in `DeepSDF/`, `Dgci/`, `Labeling/` and `AirMorph/` comes from the authors listed below and keeps their licenses.

### Data

- ATM'22: M. Zhang et al., "Multi-site, multi-domain airway tree modeling", *Medical Image Analysis*, 2023. [doi:10.1016/j.media.2023.102957](https://doi.org/10.1016/j.media.2023.102957)
- AIIB23: Y. Nan et al., "Hunting imaging biomarkers in pulmonary fibrosis: benchmarks of the AIIB23 challenge", *Medical Image Analysis*, 2024. [doi:10.1016/j.media.2024.103253](https://doi.org/10.1016/j.media.2024.103253)

### Methods and code

- DeepSDF: J. J. Park et al., "DeepSDF: Learning continuous signed distance functions for shape representation", CVPR 2019. [Code](https://github.com/facebookresearch/DeepSDF)
- SDF loss: M. Zhang et al., "Implicit representation embraces challenging attributes of pulmonary airway tree structures", MICCAI 2024.
- IPGN: K. Xie et al., "Efficient anatomical labeling of pulmonary tree structures via deep point-graph representation-based implicit fields", *Medical Image Analysis*, 2025. [doi:10.1016/j.media.2024.103367](https://doi.org/10.1016/j.media.2024.103367), [code](https://github.com/M3DV/pulmonary-tree-labeling)
- AirMorph and AirwaySignature: M. Zhang et al., "AirMorph: Topology-preserving deep learning for pulmonary airway analysis", 2025. [arXiv:2412.11039](https://arxiv.org/abs/2412.11039), [code](https://github.com/EndoluminalSurgicalVision-IMR/AirMorph)
- SyGN: B. B. Avants et al., "The optimal template effect in hippocampus studies of diseased populations", *NeuroImage*, 2010. [doi:10.1016/j.neuroimage.2009.09.062](https://doi.org/10.1016/j.neuroimage.2009.09.062)
- ANTsPy: N. J. Tustison et al., "The ANTsX ecosystem for quantitative biological and medical imaging", *Scientific Reports*, 2021. [doi:10.1038/s41598-021-87564-6](https://doi.org/10.1038/s41598-021-87564-6), [code](https://github.com/ANTsX/ANTsPy)
- Voxel VAE design: A. Brock et al., "Generative and discriminative voxel modeling with convolutional neural networks", 2016. [arXiv:1608.04236](https://arxiv.org/abs/1608.04236)
