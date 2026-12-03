"""Vegetation-index segmentation, leaf clipping and optional spectral quality control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.io import loadmat

from .envi_io import write_envi
from .utils import align_wavelengths, ensure_outdir, load_wavelengths, nearest_band


def _compute_index(cube: np.ndarray, index: str,
                   wavelengths: Optional[np.ndarray] = None, *,
                   red_idx: Optional[int] = None, green_idx: Optional[int] = None,
                   rededge_idx: Optional[int] = None, nir_idx: Optional[int] = None) -> np.ndarray:
    """Return 2D NDVI, CI-RedEdge or GCI for a calibrated reflectance cube."""
    index = index.lower().replace('-', '').replace('_', '')
    if index not in ('ndvi', 'ciredge', 'gci'):
        raise ValueError('index must be one of: ndvi, ciredge, gci')
    if wavelengths is not None:
        wavelengths = align_wavelengths(wavelengths, cube.shape[2])
        nir_idx = nearest_band(wavelengths, 850.0)
        red_idx = nearest_band(wavelengths, 660.0) if index == 'ndvi' else red_idx
        rededge_idx = nearest_band(wavelengths, 710.0) if index == 'ciredge' else rededge_idx
        green_idx = nearest_band(wavelengths, 550.0) if index == 'gci' else green_idx
    else:
        needed = {'ndvi': (red_idx, nir_idx), 'ciredge': (rededge_idx, nir_idx),
                  'gci': (green_idx, nir_idx)}[index]
        if any(v is None for v in needed):
            raise ValueError('Vegetation index needs wavelengths_mat/csv, calibrated MAT wavelength, '
                             'or explicit band indices when calling _compute_index')
    a = np.asarray(cube, dtype=np.float32)
    nir = a[..., nir_idx]
    with np.errstate(divide='ignore', invalid='ignore'):
        if index == 'ndvi':
            red = a[..., red_idx]
            denominator = nir + red
            values = np.divide(nir - red, denominator,
                               out=np.zeros_like(nir), where=np.abs(denominator) > 1e-12)
        else:
            comparison = a[..., rededge_idx if index == 'ciredge' else green_idx]
            values = np.divide(nir, comparison,
                               out=np.zeros_like(nir), where=np.abs(comparison) > 1e-12) - 1.0
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _make_mask(index_image: np.ndarray, *, mode: str, threshold: Optional[float] = None,
               min_area: int = 100) -> np.ndarray:
    """Otsu or manual index threshold, morphology and minimum contour area."""
    img = np.nan_to_num(np.asarray(index_image, dtype=np.float32), nan=0.0)
    if min_area < 1:
        raise ValueError('min_area must be >= 1')
    if mode == 'auto':
        norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif mode == 'manual':
        if threshold is None or not np.isfinite(threshold):
            raise ValueError('manual mode requires a finite threshold_value')
        binary = (img > threshold).astype(np.uint8) * 255
    else:
        raise ValueError('threshold_mode must be auto or manual')
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(binary)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(result, [contour], -1, 255, -1)
    return result.astype(bool)


def _clip_regions(mask: np.ndarray, *, mode: str, size: int = 30,
                  pad: int = 0) -> List[Tuple[int, int, int, int]]:
    """Get (x,y,w,h) boxes for leaf candidates (square or tight)."""
    if mode not in ('square', 'tight'):
        raise ValueError('crop_mode must be square or tight')
    if size < 1 or pad < 0:
        raise ValueError('crop_size must be positive and pad nonnegative')
    binary = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = mask.shape
    boxes: List[Tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if mode == 'square':
            width, height = min(size, W), min(size, H)
            cx, cy = x + w // 2, y + h // 2
            x0 = max(0, min(cx - width // 2, W - width))
            y0 = max(0, min(cy - height // 2, H - height))
            boxes.append((x0, y0, width, height))
        else:
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes


def _center_roi_mean_spectrum(cube: np.ndarray, roi: int = 5) -> np.ndarray:
    """Mean full spectrum of a center ROI; roi=1 selects only center pixel."""
    if roi < 1 or roi % 2 == 0:
        raise ValueError('qc_roi must be a positive odd number (1,3,5,...)')
    h, w, b = cube.shape
    half = roi // 2
    cy, cx = h // 2, w // 2
    patch = cube[max(0, cy-half):min(h, cy+half+1),
                 max(0, cx-half):min(w, cx+half+1), :]
    return np.asarray(patch, dtype=float).reshape(-1, b).mean(axis=0)


def _get_wavelengths(mat_data: dict, n_bands: int, wavelengths_mat: Optional[str],
                     wavelengths_csv: Optional[str]) -> np.ndarray:
    wavelengths = load_wavelengths(wavelengths_mat=wavelengths_mat,
                                   wavelengths_csv=wavelengths_csv, n_bands=n_bands)
    if wavelengths is None and 'wavelength' in mat_data:
        wavelengths = align_wavelengths(mat_data['wavelength'], n_bands)
    if wavelengths is None:
        raise ValueError('Missing wavelengths: supply wavelengths_mat / wavelengths_csv, '
                         'or use calibrated MAT with wavelength metadata. '
                         'Band-index guesses are not safe for plant QC.')
    return wavelengths


def _remove_stale_pair(stem: Path) -> None:
    """Remove only the matching opposite-status files from earlier QC runs."""
    for suffix in ('.hdr', '.img'):
        target = Path(str(stem) + suffix)
        if target.exists():
            target.unlink()


def clip_sample(sample_mat_stem: str, *, index: str,
                wavelengths_mat: Optional[str] = None,
                wavelengths_csv: Optional[str] = None,
                threshold_mode: str = 'auto', threshold_value: Optional[float] = None,
                min_area: int = 100, crop_mode: str = 'square',
                crop_size: int = 30, pad: int = 0, outdir: Optional[str] = None,
                qc_enable: bool = False, qc_mode: str = 'relative',
                qc_require_green: bool = True, qc_nir_min: float = 0.15,
                qc_nir_nm: float = 850.0, qc_roi: int = 5,
                qc_print: bool = False, qc_rejected_subdir: str = 'rejected_qc') -> List[str]:
    """Clip one calibrated <stem>_R.mat and optionally apply per-crop QC.

    QC 'relative' (default) keeps NIR > Red and (optionally) Green > Red.
    QC 'nir_threshold' keeps NIR >= qc_nir_min (legacy absolute method).
    QC uses mean spectrum of a centered ROI, not voting across crops.
    Rejected clips are saved to rejected_qc; no crops are lost automatically.
    """
    path = Path(sample_mat_stem + '_R.mat')
    if not path.is_file():
        raise FileNotFoundError(path)
    mat = loadmat(path)
    if 'R_plant' not in mat:
        raise KeyError(f"Missing R_plant in {path}")
    cube = np.asarray(mat['R_plant'], dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError('R_plant must have (H,W,B) shape')
    wl = _get_wavelengths(mat, cube.shape[2], wavelengths_mat, wavelengths_csv)
    mask = _make_mask(_compute_index(cube, index, wl), mode=threshold_mode,
                      threshold=threshold_value, min_area=min_area)
    boxes = _clip_regions(mask, mode=crop_mode, size=crop_size, pad=pad)
    if outdir is None:
        outdir = str(path.parent / 'clipped_hypercubes')
    ensure_outdir(outdir)
    rejected_dir = Path(outdir) / qc_rejected_subdir
    if qc_enable:
        if qc_mode not in ('relative', 'nir_threshold'):
            raise ValueError('qc_mode must be relative or nir_threshold')
        _center_roi_mean_spectrum(np.zeros((1, 1, cube.shape[2]), dtype=np.float32), qc_roi)  # validate
        ensure_outdir(str(rejected_dir))
        red_idx = nearest_band(wl, 660.0) if qc_mode == 'relative' else None
        green_idx = nearest_band(wl, 550.0) if qc_mode == 'relative' and qc_require_green else None
        nir_idx = nearest_band(wl, qc_nir_nm)
    saved: List[str] = []
    rejected_count = 0
    for i, (x, y, w, h) in enumerate(boxes, 1):
        clip = cube[y:y+h, x:x+w, :]
        leaf_name = f'{Path(sample_mat_stem).name}_leaf{i}'
        kept_stem = Path(outdir) / leaf_name
        rejected_stem = rejected_dir / leaf_name
        keep = True
        if qc_enable:
            spec = _center_roi_mean_spectrum(clip, qc_roi)
            nir = float(spec[nir_idx])
            if qc_mode == 'relative':
                red = float(spec[red_idx])
                green = float(spec[green_idx]) if qc_require_green else float('nan')
                keep = bool(np.isfinite(nir) and np.isfinite(red) and nir > red and
                            (not qc_require_green or (np.isfinite(green) and green > red)))
            else:
                red = green = float('nan')
                keep = bool(np.isfinite(nir) and nir >= qc_nir_min)
            if qc_print:
                detail = (f'Green={green:.4f} Red={red:.4f} NIR={nir:.4f}'
                          if qc_mode == 'relative' else f'NIR={nir:.4f} (min={qc_nir_min:.4f})')
                print(f'{leaf_name} | center ROI {qc_roi}x{qc_roi} | {detail} | '
                      f'{"KEEP" if keep else "REJECT"}')
        if keep:
            write_envi(str(kept_stem), clip, wavelengths=wl, description='Clipped leaf hypercube')
            saved.append(str(kept_stem))
            if qc_enable:
                _remove_stale_pair(rejected_stem)
        else:
            write_envi(str(rejected_stem), clip, wavelengths=wl,
                       description='Rejected candidate leaf hypercube')
            _remove_stale_pair(kept_stem)
            rejected_count += 1
    if qc_enable and qc_print:
        print(f'{path.stem}: kept {len(saved)}, rejected {rejected_count} (QC: {qc_mode})')
    return saved


def clip_folder(folder: str, *, index: str,
                wavelengths_mat: Optional[str] = None, wavelengths_csv: Optional[str] = None,
                threshold_mode: str = 'auto', threshold_value: Optional[float] = None,
                min_area: int = 100, crop_mode: str = 'square',
                crop_size: int = 30, pad: int = 0, outdir: Optional[str] = None,
                qc_enable: bool = False, qc_mode: str = 'relative',
                qc_require_green: bool = True, qc_nir_min: float = 0.15,
                qc_nir_nm: float = 850.0, qc_roi: int = 5,
                qc_print: bool = False, qc_rejected_subdir: str = 'rejected_qc') -> Dict[str, List[str]]:
    """Clip all calibrated *_R.mat files in a folder. Returns kept stems."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(root)
    results: Dict[str, List[str]] = {}
    for filename in sorted(root.iterdir()):
        if not filename.is_file() or not filename.name.lower().endswith('_r.mat'):
            continue
        base = str(filename)[:-6]
        results[base] = clip_sample(
            base, index=index, wavelengths_mat=wavelengths_mat, wavelengths_csv=wavelengths_csv,
            threshold_mode=threshold_mode, threshold_value=threshold_value,
            min_area=min_area, crop_mode=crop_mode, crop_size=crop_size, pad=pad,
            outdir=outdir, qc_enable=qc_enable, qc_mode=qc_mode,
            qc_require_green=qc_require_green, qc_nir_min=qc_nir_min,
            qc_nir_nm=qc_nir_nm, qc_roi=qc_roi, qc_print=qc_print,
            qc_rejected_subdir=qc_rejected_subdir)
    return results


def _add_cli_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument('--index', choices=['ndvi', 'ciredge', 'gci'], default='ndvi')
    sp.add_argument('--wavelengths-mat')
    sp.add_argument('--wavelengths-csv')
    sp.add_argument('--threshold-mode', choices=['auto', 'manual'], default='auto')
    sp.add_argument('--threshold-value', type=float)
    sp.add_argument('--min-area', type=int, default=100)
    sp.add_argument('--crop-mode', choices=['square', 'tight'], default='square')
    sp.add_argument('--crop-size', type=int, default=30)
    sp.add_argument('--pad', type=int, default=0)
    sp.add_argument('--outdir')
    sp.add_argument('--qc', action='store_true')
    sp.add_argument('--qc-mode', choices=['relative', 'nir_threshold'], default='relative')
    sp.add_argument('--qc-no-green', action='store_true')
    sp.add_argument('--qc-nir-min', type=float, default=0.15)
    sp.add_argument('--qc-nir-nm', type=float, default=850.0)
    sp.add_argument('--qc-roi', type=int, default=5)
    sp.add_argument('--qc-print', action='store_true')


def main(argv: Optional[List[str]] = None) -> None:
    """Legacy module CLI; the published unified CLI is mvos-hsi clipping folder."""
    parser = argparse.ArgumentParser(prog='mvos-hsi-clip')
    sub = parser.add_subparsers(dest='cmd', required=True)
    single = sub.add_parser('clip', help='Clip one MAT sample stem')
    single.add_argument('--stem', required=True)
    _add_cli_flags(single)
    folder = sub.add_parser('clip-folder', help='Clip all calibrated MAT samples')
    folder.add_argument('--folder', required=True)
    _add_cli_flags(folder)
    a = parser.parse_args(argv)
    options = dict(index=a.index, wavelengths_mat=a.wavelengths_mat,
                   wavelengths_csv=a.wavelengths_csv, threshold_mode=a.threshold_mode,
                   threshold_value=a.threshold_value, min_area=a.min_area,
                   crop_mode=a.crop_mode, crop_size=a.crop_size, pad=a.pad,
                   outdir=a.outdir, qc_enable=a.qc, qc_mode=a.qc_mode,
                   qc_require_green=not a.qc_no_green, qc_nir_min=a.qc_nir_min,
                   qc_nir_nm=a.qc_nir_nm, qc_roi=a.qc_roi, qc_print=a.qc_print)
    result = clip_sample(a.stem, **options) if a.cmd == 'clip' else clip_folder(a.folder, **options)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
