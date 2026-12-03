"""Spatial hyperspectral data augmentation without legacy imgaug dependency.

All operations use the same spatial mapping for every band; spectra are never
mixed across wavelength channels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.ndimage import affine_transform

from .envi_io import read_envi, write_envi
from .utils import ensure_outdir, load_wavelengths


def _choose_range(rng: np.random.Generator, value: Optional[tuple],
                  default: float) -> float:
    if value is None:
        return default
    if len(value) != 2 or float(value[0]) > float(value[1]):
        raise ValueError('Transform ranges must be a pair (minimum, maximum)')
    return float(rng.uniform(value[0], value[1]))


def _augment_cube(cube: np.ndarray, *, rng: np.random.Generator,
                  flip: bool, rotate: Optional[tuple], shear: Optional[tuple],
                  scale: Optional[tuple]) -> np.ndarray:
    """Apply one random spatial transformation to all spectral bands together."""
    a = np.asarray(cube, dtype=np.float32)
    if flip and rng.random() < 0.5:
        a = np.fliplr(a)
    angle = np.deg2rad(_choose_range(rng, rotate, 0.0))
    shear_angle = np.deg2rad(_choose_range(rng, shear, 0.0))
    zoom = _choose_range(rng, scale, 1.0)
    if zoom <= 0:
        raise ValueError('Scale factors must be positive')
    if abs(angle) < 1e-14 and abs(shear_angle) < 1e-14 and abs(zoom - 1) < 1e-14:
        return np.ascontiguousarray(a)
    # Matrix in (x,y) coordinates; affine_transform maps output -> input.
    cs, sn = np.cos(angle), np.sin(angle)
    forward_xy = np.array([[cs, -sn], [sn, cs]], dtype=float) @ \
                 np.array([[1.0, np.tan(shear_angle)], [0.0, 1.0]]) @ \
                 (np.eye(2) * zoom)
    inverse_xy = np.linalg.inv(forward_xy)
    h, w, b = a.shape
    center_xy = np.array([(w-1)/2, (h-1)/2])
    offset_xy = center_xy - inverse_xy @ center_xy
    inverse_rc = inverse_xy[::-1, ::-1]
    offset_rc = offset_xy[::-1]
    out = np.empty_like(a)
    for i in range(b):
        out[..., i] = affine_transform(a[..., i], inverse_rc, offset_rc,
                                      output_shape=(h, w), order=1,
                                      mode='constant', cval=0.0,
                                      prefilter=False)
    return out


def augment_image(path: str, num_aug: int, outdir: Optional[str] = None, *,
                  flip: bool = False, rotate: Optional[tuple] = None,
                  shear: Optional[tuple] = None, scale: Optional[tuple] = None,
                  seed: Optional[int] = None) -> List[str]:
    """Augment an ENVI HDR or MAT hypercube and save ``num_aug`` variants.

    Returns filenames without extensions, matching the original public API.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if num_aug < 1:
        raise ValueError('num_aug must be >= 1')
    if not any((flip, rotate is not None, shear is not None, scale is not None)):
        raise ValueError('Enable at least one augmentation: flip, rotate, shear or scale')
    dest = Path(outdir) if outdir is not None else source.parent / 'augmented_hypercubes'
    ensure_outdir(str(dest))
    if source.suffix.lower() == '.mat':
        m = sio.loadmat(source)
        key = next((k for k in ('R_plant','R_Leaf','F_plant','F_Leaf') if k in m), None)
        if key is None:
            raise KeyError('MAT needs R_plant, R_Leaf, F_plant or F_Leaf')
        cube = np.asarray(m[key], dtype=np.float32)
        wl = load_wavelengths(envi_header_meta=m, n_bands=cube.shape[-1]) if 'wavelength' in m else None
    elif source.suffix.lower() == '.hdr':
        cube, meta = read_envi(str(source))
        wl = load_wavelengths(envi_header_meta=meta, n_bands=cube.shape[-1])
    else:
        raise ValueError('Expected .mat or .hdr file')
    rng = np.random.default_rng(seed)
    stems: List[str] = []
    for n in range(1, num_aug+1):
        transformed = _augment_cube(cube, rng=rng, flip=flip, rotate=rotate,
                                    shear=shear, scale=scale)
        basename = f'{source.stem}_aug{n}'
        if source.suffix.lower() == '.mat':
            payload = {'R_Leaf': transformed}
            if wl is not None:
                payload['wavelength'] = wl
            sio.savemat(dest / (basename + '.mat'), payload)
        else:
            write_envi(str(dest / basename), transformed, wavelengths=wl,
                       description='Augmented hyperspectral cube')
        stems.append(basename)
    return stems


def augment_folder(folder: str, num_aug: int, outdir: Optional[str] = None,
                   **kwargs) -> Dict[str, List[str]]:
    """Augment each MAT/HDR in a folder (not recursively)."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(root)
    candidates = sorted(p for p in root.iterdir() if p.is_file() and
                        p.suffix.lower() in ('.hdr', '.mat'))
    return {str(p): augment_image(str(p), num_aug, outdir=outdir, **kwargs)
            for p in candidates}


def augment_classes(root: str, num_aug: int, outdir: Optional[str] = None,
                    **kwargs) -> Dict[str, Dict[str, List[str]]]:
    """Augment each class subfolder and preserve classes in output folders."""
    path = Path(root)
    if not path.is_dir():
        raise NotADirectoryError(path)
    result = {}
    for cls in sorted(p for p in path.iterdir() if p.is_dir()):
        destination = str(Path(outdir) / cls.name) if outdir else None
        result[cls.name] = augment_folder(str(cls), num_aug, outdir=destination, **kwargs)
    return result


def main(argv: Optional[List[str]] = None) -> None:
    """Module CLI with image/folder/classes subcommands."""
    parser = argparse.ArgumentParser(prog='mvos-hsi-augment')
    sub = parser.add_subparsers(dest='command', required=True)
    for name, source_arg in [('image', 'path'), ('folder', 'folder'), ('classes', 'root')]:
        sp = sub.add_parser(name)
        sp.add_argument('--'+source_arg, required=True)
        sp.add_argument('--num', type=int, default=3)
        sp.add_argument('--outdir')
        sp.add_argument('--flip', action='store_true')
        sp.add_argument('--rotate', nargs=2, type=float)
        sp.add_argument('--shear', nargs=2, type=float)
        sp.add_argument('--scale', nargs=2, type=float)
        sp.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    options = dict(flip=args.flip, rotate=tuple(args.rotate) if args.rotate else None,
                   shear=tuple(args.shear) if args.shear else None,
                   scale=tuple(args.scale) if args.scale else None, seed=args.seed)
    if args.command == 'image':
        out = augment_image(args.path, args.num, outdir=args.outdir, **options)
    elif args.command == 'folder':
        out = augment_folder(args.folder, args.num, outdir=args.outdir, **options)
    else:
        out = augment_classes(args.root, args.num, outdir=args.outdir, **options)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
