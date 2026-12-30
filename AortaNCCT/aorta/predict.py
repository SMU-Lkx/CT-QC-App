"""Single-volume NIfTI inference and native nnU-Net folder inference."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.special import expit, softmax

from . import spatial
from .models import CONFIG, CTA, NNUNET, ROOT, WHOLE, build, nnunet_predictor


def whole_input(image, mask):
    """Resample the pre-cropped volume and its body mask on the original physical grid."""
    import SimpleITK as sitk
    scan, body = sitk.ReadImage(str(image)), sitk.ReadImage(str(mask))
    if scan.GetDimension() != 3 or not scan.IsSameImageGeometryAs(body):
        raise ValueError("Expected matching 3D scan and body mask grids")
    if scan.GetSize() != (128, 128, 128):
        size = (128, 128, 128)
        spacing = tuple(n * s / 128 for n, s in zip(scan.GetSize(), scan.GetSpacing()))
        grid = sitk.Image(size, scan.GetPixelID())
        grid.SetDirection(scan.GetDirection())
        grid.SetOrigin(scan.GetOrigin())
        grid.SetSpacing(spacing)
        scan = sitk.Resample(scan, grid, sitk.Transform(), sitk.sitkBSpline)
        body = sitk.Resample(body, grid, sitk.Transform(), sitk.sitkNearestNeighbor)
    x = sitk.GetArrayFromImage(scan).astype(np.float32)
    inside = sitk.GetArrayFromImage(body) > 0.5
    if not inside.any() or not np.isfinite(x).all():
        raise ValueError("Empty mask or invalid intensity")
    return (np.clip((x + 100) / 500, 0, 1) * inside)[None]


def classification(name, scores, weights, checkpoint=None, threshold=None):
    if name in WHOLE:
        probabilities = softmax(scores)
        positive = probabilities.argmax() != 0
        result = {}
    else:
        if name == "C1":
            path = checkpoint or weights / "cta/C1/probe_both.json"
            binary, three = json.loads(path.read_text())

            def linear(head):
                x = (scores - head["mean"]) / head["scale"]
                return x @ np.asarray(head["coef"]).T + head["intercept"]

            p = expit(linear(binary)[0])
            probabilities = softmax(linear(three))
        else:
            p = softmax(scores[:2])[1]
            probabilities = softmax(scores[2:])
        cut = CONFIG["thresholds"][name] if threshold is None else threshold
        positive = p >= cut
        result = dict(binary_probability=float(p), threshold=cut)
    names = ["negative", "A", "B"]
    result.update(detected=bool(positive), prediction=names[probabilities.argmax()],
                  probabilities=dict(zip(names, probabilities.tolist())))
    return result


@torch.inference_mode()
def predict(args):
    device = torch.device(args.device)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    name = args.model
    if name in NNUNET:
        if not args.input.is_dir() or not any(args.input.glob("*_0000.nii.gz")):
            raise ValueError("Expected an input folder containing CASE_0000.nii.gz")
        net = nnunet_predictor(name, args.weights, device, args.final)
        net.predict_from_files(str(args.input), str(args.output), save_probabilities=False,
                               overwrite=False, num_processes_preprocessing=1,
                               num_processes_segmentation_export=1)
        return
    model = build(name, args.weights, checkpoint=args.checkpoint).to(device)
    if name in WHOLE:
        x = whole_input(args.input, args.mask)
    else:
        image = nib.load(args.input)
        if len(image.shape) != 3:
            raise ValueError("A single 3D NIfTI volume is required")
        if name.startswith("S"):
            from monai.inferers import sliding_window_inference
            shape, transform = spatial.grid(image, spacing=CONFIG["spacing_mm"])
            data = spatial.normalize(image, shape, transform).astype(np.float16)
            x = torch.from_numpy(data.astype(np.float32))[None, None]
            logits = sliding_window_inference(x, (CONFIG["segmentation_size"],) * 3, 1, model,
                                             overlap=CONFIG["overlap"], mode="gaussian", cval=-1.,
                                             sw_device=device, device="cpu")
            if not torch.isfinite(logits).all():
                raise ValueError("Invalid segmentation output")
            labels = logits[0].argmax(0).numpy().astype(np.uint8)
            native = spatial.restore(labels, image.shape, transform)
            out = nib.Nifti1Image(native, image.affine, image.header.copy())
            out.set_data_dtype(np.uint8)
            nib.save(out, args.output)
            return
        x = spatial.classify(image, CONFIG["classification_size"]).astype(np.float16).astype(np.float32)
    z = model(torch.from_numpy(x)[None].to(device))
    if isinstance(z, tuple):
        z = z[0]
    result = classification(name, z[0].float().cpu().numpy(), args.weights, args.checkpoint, args.threshold)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=WHOLE + CTA + NNUNET)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.model in WHOLE and not args.mask:
        parser.error("Whole-aorta classification requires --mask BODY.nii.gz")
    if args.final and args.model not in ("101", "102"):
        parser.error("--final is available for 101 and 102")
    if args.checkpoint and args.model in NNUNET:
        parser.error("Use --weights to supply an nnU-Net model tree")
    if args.model.startswith("C") and args.model in CTA and args.checkpoint and args.threshold is None:
        parser.error("Specify --threshold determined on the validation set for this checkpoint")
    if args.threshold is not None and (args.model not in CTA[:3] or not 0 <= args.threshold <= 1):
        parser.error("--threshold must be in [0, 1] for C1, C2 or C3")
    predict(args)
