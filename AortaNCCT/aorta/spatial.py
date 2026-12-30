import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


def grid(image, *, size=None, spacing=None):
    """Return destination shape and destination-index to native-index transform."""
    affine = image.affine
    bounds = nib.affines.apply_affine(affine, np.asarray(list(
        np.ndindex(2, 2, 2))) * (np.asarray(image.shape) - 1))
    extent = np.ptp(bounds, axis=0)
    if size is not None:
        spacing = max(extent) / (size - 1)
        shape = np.repeat(size, 3)
    else:
        shape = np.ceil(extent / spacing).astype(int) + 1
    dst = np.diag([spacing, spacing, spacing, 1.])
    dst[:3, 3] = bounds.mean(0) - (shape - 1) * spacing / 2
    return tuple(shape), np.linalg.solve(affine, dst)


def resample(a, shape, matrix, order, fill, dtype):
    return ndi.affine_transform(a, matrix, output_shape=shape, order=order,
                                output=dtype, cval=fill, prefilter=False)


def normalize(image, shape, transform):
    a = np.asanyarray(image.dataobj)
    lo, hi = np.percentile(a, [0.05, 99.95])
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Invalid intensity window")
    x = resample(a, shape, transform, 1, lo, np.float32)
    x -= lo
    x *= 2 / (hi - lo)
    x -= 1
    return np.clip(x, -1, 1, out=x)


def classify(image, size):
    return normalize(image, *grid(image, size=size))[None]


def segmentation(image, mask, spacing):
    shape, transform = grid(image, spacing=spacing)
    x = normalize(image, shape, transform)
    y = resample(np.asanyarray(mask.dataobj), shape, transform, 0, 0, np.uint8)
    return x, y, transform


def restore(prediction, shape, transform):
    return resample(prediction, shape, np.linalg.inv(transform), 0, 0, np.uint8)


def patch(x, y, coords, size, foreground, rng):
    dims = np.array(x.shape)
    low = np.minimum(0, dims - size)
    high = np.maximum(0, dims - size)
    if foreground:
        center = coords[rng.integers(len(coords))]
        origin = np.clip(center - size // 2, low, high)
    else:
        origin = rng.integers(low, high + 1)
    box = tuple(slice(max(0, start), start + size) for start in origin)
    pad = list(zip(np.maximum(-origin, 0), np.maximum(origin + size - dims, 0)))
    return (np.pad(x[box], pad, constant_values=-1).astype(np.float32)[None],
            np.pad(y[box], pad).astype(np.int64)[None])
