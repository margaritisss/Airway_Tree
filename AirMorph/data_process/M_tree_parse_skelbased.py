import numpy as np
from scipy import ndimage
import skimage.measure as measure
import pycuda.driver as drv
from pycuda.compiler import SourceModule


ad_matric_global = None

# Compiled once on first call; reused for every patient.
_cuda_mod = None
_cuda_kernel = None

def _get_cuda_kernel():
    global _cuda_mod, _cuda_kernel
    if _cuda_kernel is None:
        _cuda_mod = SourceModule("""
            __global__ void binary_dilation_and_adjacency_parallel(
                int *bifurcation_labeled, int *cd, int *ad_matric, int num, int num_cd, int sx, int sy, int sz
            ) {
                int label = blockIdx.x * blockDim.x + threadIdx.x + 1; // label is 1-indexed

                if (label > num) return;

                for (int z = 0; z < sz; z++) {
                    for (int y = 0; y < sy; y++) {
                        for (int x = 0; x < sx; x++) {
                            int idx = z + y * sz + x * sy * sz;
                            int cd_cur = (bifurcation_labeled[idx] == label) ? 1 : 0;
                            if (cd_cur == 1) {
                                for (int dz = -1; dz <= 1; dz++) {
                                    for (int dy = -1; dy <= 1; dy++) {
                                        for (int dx = -1; dx <= 1; dx++) {
                                            int nx = x + dx;
                                            int ny = y + dy;
                                            int nz = z + dz;

                                            if (nx >= 0 && nx < sx && ny >= 0 && ny < sy && nz >= 0 && nz < sz) {
                                                int n_idx = nz + ny * sz + nx * sy * sz;
                                                int neighbor_value = cd[n_idx];
                                                if (neighbor_value > 0) {
                                                    atomicOr(&ad_matric[(label - 1) * num_cd + (neighbor_value - 1)], 1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        """)
        _cuda_kernel = _cuda_mod.get_function("binary_dilation_and_adjacency_parallel")
    return _cuda_kernel


def large_connected_domain(label):
   
    cd, num = measure.label(label, return_num=True, connectivity=1)
    volume = np.zeros([num])
    for k in range(num):
        volume[k] = ((cd == (k + 1)).astype(np.uint8)).sum() 
    volume_sort = np.argsort(volume)
    # print(volume_sort)
    label = (cd == (volume_sort[-1] + 1)).astype(np.uint8) 

    ###########################
    # neighbor_filter = ndimage.generate_binary_structure(3, 1)
    # skeleton_filtered = ndimage.convolve(label, neighbor_filter) * label
    # label[skeleton_filtered<5] = 0
    ###########################

    label = ndimage.binary_fill_holes(label)
    label = label.astype(np.uint8)
    return label


def skeleton_parsing(skeleton):

    # separate the skeleton
    neighbor_filter = ndimage.generate_binary_structure(3, 3)
    skeleton_filtered = ndimage.convolve(skeleton, neighbor_filter) * skeleton
    skeleton_parse = skeleton.copy()
    skeleton_parse[skeleton_filtered > 3] = 0 

    nd_labels, num = ndimage.label(skeleton_parse, structure=neighbor_filter)
    sizes = np.bincount(nd_labels.ravel())
    mask = sizes > 1
    mask[0] = False
    skeleton_parse = mask[nd_labels]

    cd, num = ndimage.label(skeleton_parse, structure=neighbor_filter)
    return skeleton_parse, cd, num


def airway_parsing(skeleton_parse, label, cd):

    # parse the airway tree
    edt, inds = ndimage.distance_transform_edt(
        1 - skeleton_parse, return_indices=True)

    tree_parsing = cd[inds[0, ...], inds[1, ...],
                      inds[2, ...]] * label

    return tree_parsing


def loc_trachea_vectorized(tree_parsing: np.ndarray, num) -> int:

    # Compute volumes for all regions at once using histogram
    # +1 to handle zero-index and slice off zero volume
    volumes = np.bincount(tree_parsing.flatten(), minlength=num+1)[1:num+1]
    # Find the index of the region with the maximum volume
    trachea_index = np.argmax(volumes) + 1

    return trachea_index


def adjacent_map_cuda(skeleton, skeleton_parse, cd):
    """ Compute adjacency map of parsed skeleton. Use pycuda acceleration. """

    bifurcation = skeleton - skeleton_parse
    structure = np.ones((3, 3, 3), dtype=bool)

    bifurcation_labeled, num_features = ndimage.label(
        bifurcation, structure=structure)
    # ndimage.label may return int64 on some platforms; kernel expects int32.
    bifurcation_labeled = np.ascontiguousarray(bifurcation_labeled, dtype=np.int32)
    cd = np.ascontiguousarray(cd, dtype=np.int32)

    sx, sy, sz = bifurcation_labeled.shape
    num = num_features
    num_cd = int(cd.max())

    ad_matric = np.zeros((num, num_cd), dtype=np.int32)

    bifurcation_labeled_gpu = drv.mem_alloc(bifurcation_labeled.nbytes)
    ad_matric_gpu = drv.mem_alloc(ad_matric.nbytes)
    cd_gpu = drv.mem_alloc(cd.nbytes)

    drv.memcpy_htod(bifurcation_labeled_gpu, bifurcation_labeled)
    drv.memcpy_htod(ad_matric_gpu, ad_matric)
    drv.memcpy_htod(cd_gpu, cd)

    block_size = 256
    grid_size = (num + block_size - 1) // block_size

    _get_cuda_kernel()(
        bifurcation_labeled_gpu, cd_gpu, ad_matric_gpu,
        np.int32(num), np.int32(num_cd), np.int32(sx), np.int32(sy), np.int32(sz),
        block=(block_size, 1, 1), grid=(grid_size, 1),
    )

    drv.memcpy_dtoh(ad_matric, ad_matric_gpu)
    drv.memcpy_dtoh(cd, cd_gpu)

    bifurcation_labeled_gpu.free()
    ad_matric_gpu.free()
    cd_gpu.free()

    # Each row of ad_matric encodes which segments touch bifurcation node i.
    # Segments j1, j2 are adjacent iff they share at least one bifurcation node:
    # equivalent to (ad_matric.T @ ad_matric) > 0, diagonal zeroed.
    adj = (ad_matric.T @ ad_matric).astype(np.int32)
    np.fill_diagonal(adj, 0)
    adjent_map = (adj > 0).astype(np.int32)

    return adjent_map


def parent_children_map(
    ad_matric: np.ndarray,
    trachea: int,
    num: int,
):

    # build the parent map and children map
    parent_map = np.zeros((num, num), dtype=np.uint8)
    children_map = np.zeros((num, num), dtype=np.uint8)
    generation = np.zeros((num), dtype=np.uint8)
    processed = np.zeros((num), dtype=np.uint8)

    processing = [trachea - 1]
    parent_map[trachea - 1, trachea - 1] = 1
    while len(processing) > 0:
        iteration = processing
        processed[processing] = 1
        processing = []
        while len(iteration) > 0:
            cur = iteration.pop()
            children = np.where(ad_matric[cur, :] > 0)[0]
            for i in range(len(children)):
                cur_child = children[i]
                if parent_map[cur_child, :].sum() == 0:
                    parent_map[cur_child, cur] = 1
                    children_map[cur, cur_child] = 1
                    generation[cur_child] = generation[cur] + 1
                    processing.append(cur_child)
                else:
                    if generation[cur] + 1 == generation[cur_child]:
                        parent_map[cur_child, cur] = 1
                        children_map[cur, cur_child] = 1

    return parent_map, children_map, generation


def tree_parse(
    bin_airway: np.ndarray,
    skeleton: np.ndarray,
):

    # NOTE: Dimension order issue!
    # In order to maintain compatability with original implementation, which is
    # nibabel-based, the input images (ITK-based) should be transposed
    # from [D, H, W] to [W, H, D].
    bin_airway = bin_airway.astype(np.uint8).T
    skeleton = skeleton.astype(np.float32).T

    skeleton_parse, cd, num = skeleton_parsing(skeleton)
    trachea_index = loc_trachea_vectorized(cd, num)
    airway_parse = airway_parsing(skeleton_parse, bin_airway, cd)

    ad_matric = adjacent_map_cuda(skeleton, skeleton_parse, cd)

    parent_map, children_map, generation = parent_children_map(
        ad_matric, trachea_index, num)

    return parent_map, children_map, generation, trachea_index, cd, airway_parse
