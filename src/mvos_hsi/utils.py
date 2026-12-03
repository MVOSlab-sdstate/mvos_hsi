"""Shared output-folder helpers and wavelength loading/alignment."""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy.io as sio


def ensure_outdir(path: str) -> None:
    """Create an output *directory* if necessary (including dotted names)."""
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)


def align_wavelengths(wavelengths: Optional[np.ndarray], n_bands: int) -> Optional[np.ndarray]:
    """Align native-band wavelengths to a spectrally binned cube.

    Supports exact matches and integer-factor spectral binning (including a
    trailing group of incomplete channels that calibration drops). Other size
    mismatches fail explicitly; silently truncating native wavelengths gives
    incorrect green/red/NIR indices.
    """
    if wavelengths is None:
        return None
    wl = np.asarray(wavelengths, dtype=float).reshape(-1)
    if n_bands < 1 or wl.size == 0 or not np.all(np.isfinite(wl)):
        raise ValueError('Wavelength vector must contain finite values and cube must have bands')
    if wl.size == n_bands:
        return wl
    factor = wl.size // n_bands
    # Example: raw 348 bands -> 116 with k=3; raw 349 -> 116, 1 dropped.
    if factor >= 2 and wl.size - n_bands * factor < factor:
        return wl[:n_bands * factor].reshape(n_bands, factor).mean(axis=1)
    raise ValueError(f'Wavelength length ({wl.size}) does not match cube bands ({n_bands}) '
                     'or a valid integer spectral-binning factor. Provide matched wavelengths.')


def load_wavelengths(*, wavelengths_mat: Optional[str] = None,
                     wavelengths_csv: Optional[str] = None,
                     envi_header_meta: Optional[Dict] = None,
                     n_bands: Optional[int] = None) -> Optional[np.ndarray]:
    """Load wavelength vector from MAT, CSV, or ENVI header; align if requested."""
    wl = None
    if wavelengths_mat:
        if not os.path.isfile(wavelengths_mat):
            raise FileNotFoundError(wavelengths_mat)
        m = sio.loadmat(wavelengths_mat)
        if 'wavelength' not in m:
            raise ValueError(f"No 'wavelength' variable in {wavelengths_mat}")
        wl = np.asarray(m['wavelength'], dtype=float).ravel()
    elif wavelengths_csv:
        if not os.path.isfile(wavelengths_csv):
            raise FileNotFoundError(wavelengths_csv)
        vals: List[float] = []
        with open(wavelengths_csv, newline='', encoding='utf-8-sig') as f:
            rows = csv.reader(f)
            header = next(rows, None)
            idx = next((i for i, v in enumerate(header or []) if 'wavelength' in v.lower()), 0)
            if header:
                try:
                    vals.append(float(header[idx]))
                except (ValueError, IndexError):
                    pass
            for row in rows:
                if len(row) > idx and row[idx].strip():
                    vals.append(float(row[idx]))
        if not vals:
            raise ValueError(f'No wavelengths in {wavelengths_csv}')
        wl = np.asarray(vals, dtype=float)
    elif envi_header_meta and 'wavelength' in envi_header_meta:
        wl = np.asarray(envi_header_meta['wavelength'], dtype=float).ravel()
    return align_wavelengths(wl, n_bands) if n_bands is not None else wl


def nearest_band(wavelengths: np.ndarray, target_nm: float) -> int:
    """Return closest band, refusing targets outside the observed wavelength range."""
    wl = np.asarray(wavelengths, dtype=float).ravel()
    if wl.size == 0 or not np.all(np.isfinite(wl)):
        raise ValueError('Wavelengths must be finite and nonempty')
    if not (float(wl.min()) <= target_nm <= float(wl.max())):
        raise ValueError(f'Target {target_nm:g} nm is outside measured wavelengths '
                         f'{wl.min():g}–{wl.max():g} nm')
    return int(np.argmin(np.abs(wl - target_nm)))
