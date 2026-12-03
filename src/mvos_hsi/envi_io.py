"""Small, dependency-free ENVI HDR/IMG reader/writer for standard numeric cubes.

Cubes are always returned in (rows, columns, bands) order. Input supports
BIL, BIP and BSQ with common ENVI numeric types, header offsets and byte order.
No Spectral Python installation is required (avoids its legacy build warning).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ENVI_DTYPES = {
    1: 'u1', 2: 'i2', 3: 'i4', 4: 'f4', 5: 'f8',
    6: 'c8', 9: 'c16', 12: 'u2', 13: 'u4', 14: 'i8', 15: 'u8',
}


def read_header(hdr_path: str) -> Dict[str, object]:
    """Parse an ENVI header (case-insensitive keys; multiline brace values)."""
    path = Path(hdr_path)
    content = path.read_text(encoding='utf-8-sig', errors='replace')
    if not content.lstrip().upper().startswith('ENVI'):
        raise ValueError(f'Not an ENVI header: {path}')
    # Split key/value fields while supporting multiline { ... } arrays.
    fields: Dict[str, object] = {}
    active_key = None
    buf = ''
    depth = 0
    for line in content.splitlines()[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith(';'):
            continue
        if active_key is None:
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            active_key = key.strip().lower()
            buf = value.strip()
            depth = buf.count('{') - buf.count('}')
        else:
            buf += ' ' + stripped
            depth += stripped.count('{') - stripped.count('}')
        if depth <= 0:
            value = buf.strip()
            if value.startswith('{') and value.endswith('}'):
                value = value[1:-1].strip()
                if active_key in ('wavelength', 'fwhm', 'band names', 'bbl'):
                    value = [item.strip() for item in value.split(',') if item.strip()]
            fields[active_key] = value
            active_key = None
            buf = ''
    if active_key is not None:
        raise ValueError(f'Unterminated ENVI header field: {active_key}')
    return fields


def _data_path(header: Path, meta: Dict[str, object]) -> Path:
    declared = meta.get('data file') or meta.get('data filename')
    if declared:
        candidate = header.parent / str(declared).strip()
        if candidate.is_file():
            return candidate
        # A producer may store a Windows path in a moved header; try basename.
        candidate = header.parent / str(declared).replace('\\', '/').split('/')[-1]
        if candidate.is_file():
            return candidate
    options = [header.with_suffix(ext) for ext in ('.img', '.IMG', '.dat', '.DAT', '.raw', '.RAW')]
    # Windows datasets sometimes use mismatched case.
    if header.parent.is_dir():
        options += [p for p in header.parent.iterdir() if p.stem.lower() == header.stem.lower() and p.suffix.lower() in ('.img', '.dat', '.raw')]
    for candidate in options:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Cannot find ENVI binary data for {header}')


def read_envi(hdr_path: str, *, copy: bool = True) -> Tuple[np.ndarray, Dict[str, object]]:
    """Read ENVI data and return ``(H,W,B)`` cube and parsed header metadata."""
    header = Path(hdr_path)
    meta = read_header(str(header))
    try:
        lines = int(meta['lines'])
        samples = int(meta['samples'])
        bands = int(meta['bands'])
        dtype_code = int(meta['data type'])
        offset = int(meta.get('header offset', '0'))
        byte_order = int(meta.get('byte order', '0'))
        interleave = str(meta.get('interleave', 'bsq')).lower().strip()
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f'Missing/invalid ENVI image metadata in {header}: {exc}') from exc
    if min(lines, samples, bands) < 1 or offset < 0:
        raise ValueError(f'Invalid ENVI dimensions or offset: {header}')
    if dtype_code not in _ENVI_DTYPES:
        raise ValueError(f'Unsupported ENVI data type {dtype_code}; supported: {sorted(_ENVI_DTYPES)}')
    if byte_order not in (0, 1):
        raise ValueError('ENVI byte order must be 0 or 1')
    if interleave not in ('bil', 'bip', 'bsq'):
        raise ValueError(f'Unsupported ENVI interleave: {interleave}')
    dtype = np.dtype(_ENVI_DTYPES[dtype_code]).newbyteorder('<' if byte_order == 0 else '>')
    binary = _data_path(header, meta)
    required = offset + lines * samples * bands * dtype.itemsize
    if binary.stat().st_size < required:
        raise ValueError(f'ENVI binary {binary} is shorter than expected ({required} bytes)')
    shape = {'bil': (lines, bands, samples), 'bip': (lines, samples, bands), 'bsq': (bands, lines, samples)}[interleave]
    arr = np.memmap(binary, dtype=dtype, mode='r', offset=offset, shape=shape)
    if interleave == 'bil':
        arr = arr.transpose(0, 2, 1)
    elif interleave == 'bsq':
        arr = arr.transpose(1, 2, 0)
    return (np.array(arr) if copy else arr), meta


def write_envi(out_stem: str, cube: np.ndarray, *, wavelengths: Optional[np.ndarray] = None,
               description: str = 'MVOS_HSI hyperspectral cube') -> Tuple[str, str]:
    """Write float32 ENVI BIL files. Returns (header_path, image_path)."""
    a = np.asarray(cube)
    if a.ndim != 3 or min(a.shape) < 1:
        raise ValueError(f'Expected nonempty (H,W,B) cube, got {a.shape}')
    h, w, b = a.shape
    path = Path(out_stem)
    if path.suffix.lower() in ('.hdr', '.img'):
        path = path.with_suffix('')
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr, img = Path(str(path) + '.hdr'), Path(str(path) + '.img')
    wl = None
    if wavelengths is not None:
        wl = np.asarray(wavelengths, dtype=float).reshape(-1)
        if len(wl) != b or not np.all(np.isfinite(wl)):
            raise ValueError(f'Wavelengths must be {b} finite values (got {wl.size})')
    safe_desc = re.sub(r'[{}\n\r]', ' ', description)
    header_lines = [
        'ENVI', f'description = {{{safe_desc}}}', f'samples = {w}',
        f'lines = {h}', f'bands = {b}', 'header offset = 0',
        'file type = ENVI Standard', 'data type = 4',
        'interleave = bil', 'byte order = 0', f'data file = {img.name}',
    ]
    if wl is not None:
        header_lines.append('wavelength units = Nanometers')
        header_lines.append('wavelength = {' + ', '.join(f'{x:.8f}' for x in wl) + '}')
    np.ascontiguousarray(a.transpose(0, 2, 1), dtype='<f4').tofile(img)
    hdr.write_text('\n'.join(header_lines) + '\n', encoding='utf-8')
    return str(hdr), str(img)
