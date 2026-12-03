"""Small, synthetic regression tests; no private plant datasets required."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat, loadmat

from mvos_hsi import (
    augment_folder, calibrate_folder, clip_folder, plot_leaf_center,
    plot_pixel, plot_roi,
)
from mvos_hsi import calibration
from mvos_hsi.envi_io import read_envi, write_envi
from mvos_hsi.utils import align_wavelengths, load_wavelengths


WAVELENGTHS = np.array([500., 550., 660., 710., 850., 950.], dtype=float)


def test_round_trip_envi_and_metadata(tmp_path):
    cube = np.arange(7*8*6, dtype=np.float32).reshape(7, 8, 6) / 10
    hdr, img = write_envi(str(tmp_path/'test'), cube, wavelengths=WAVELENGTHS)
    loaded, meta = read_envi(hdr)
    assert Path(img).exists()
    np.testing.assert_array_equal(cube, loaded)
    np.testing.assert_allclose(np.asarray(meta['wavelength'], float), WAVELENGTHS)


@pytest.mark.parametrize('interleave', ['bsq', 'bil', 'bip'])
def test_read_multiple_envi_interleaves(tmp_path, interleave):
    cube = np.arange(4*5*6, dtype=np.int16).reshape(4, 5, 6)
    if interleave == 'bsq':
        raw = cube.transpose(2, 0, 1)
    elif interleave == 'bil':
        raw = cube.transpose(0, 2, 1)
    else:
        raw = cube
    (tmp_path/'mix.img').write_bytes(raw.astype('<i2').tobytes())
    (tmp_path/'mix.HDR').write_text(f'''ENVI
samples = 5
lines = 4
bands = 6
interleave = {interleave}
data type = 2
byte order = 0
header offset = 0
''')
    result, _ = read_envi(str(tmp_path/'mix.HDR'))
    np.testing.assert_array_equal(cube, result)


def test_wavelength_binning_not_truncation():
    original = np.linspace(398.0, 1011.0, 348)
    reduced = align_wavelengths(original, 116)
    assert reduced.size == 116
    np.testing.assert_allclose(reduced[0], original[:3].mean())
    assert reduced[-1] > 1000
    with pytest.raises(ValueError):
        align_wavelengths(original, 111)


def _make_clipping_fixture(tmp_path):
    cube = np.zeros((75, 75, 6), dtype=np.float32)
    cube[..., 1] = 0.10  # green background
    cube[..., 2] = 0.20  # red background
    cube[..., 4] = 0.10  # NIR background
    # True leaf: green peak, red trough, strong NIR
    cube[8:25, 8:25, 1] = 0.40
    cube[8:25, 8:25, 2] = 0.10
    cube[8:25, 8:25, 4] = 0.80
    # False leaf-like segmentation: strong NDVI but no green bump
    cube[45:62, 45:62, 1] = 0.12
    cube[45:62, 45:62, 2] = 0.20
    cube[45:62, 45:62, 4] = 0.70
    savemat(tmp_path/'A_R.mat', {'R_plant': cube})
    savemat(tmp_path/'data_uf.mat', {'wavelength': WAVELENGTHS})
    return str(tmp_path/'data_uf.mat')


def test_relative_qc_and_rejections(tmp_path, capsys):
    wl_path = _make_clipping_fixture(tmp_path)
    result = clip_folder(str(tmp_path), index='ndvi', wavelengths_mat=wl_path,
                         threshold_mode='manual', threshold_value=0.25,
                         min_area=50, crop_size=15,
                         qc_enable=True, qc_print=True, qc_roi=5)
    assert len(result) == 1
    assert len(next(iter(result.values()))) == 1
    assert len(list((tmp_path/'clipped_hypercubes').glob('*.hdr'))) == 1
    assert len(list((tmp_path/'clipped_hypercubes'/'rejected_qc').glob('*.hdr'))) == 1
    assert 'REJECT' in capsys.readouterr().out
    hdr = list((tmp_path/'clipped_hypercubes').glob('*.hdr'))[0]
    arr, meta = read_envi(str(hdr))
    assert arr.shape == (15,15,6)
    assert float(np.asarray(meta['wavelength'],float)[4]) == 850
    # Kept leaf spectral plot works from output ENVI metadata alone.
    leaf_n = int(hdr.stem.rsplit('leaf', 1)[1])
    plot_leaf_center(str(hdr.parent), stem='A', leaves=[leaf_n],
                     save=str(tmp_path/'spectra.png'), show=False)
    assert (tmp_path/'spectra.png').is_file()
    plot_pixel(str(hdr), x=3,y=3,save=str(tmp_path/'pixel.png'),show=False)
    plot_roi(str(hdr),x0=0,y0=0,x1=5,y1=5,save=str(tmp_path/'roi.png'),show=False)
    assert (tmp_path/'pixel.png').is_file() and (tmp_path/'roi.png').is_file()


def test_qc_nir_threshold_legacy_mode(tmp_path):
    wl = _make_clipping_fixture(tmp_path)
    result = clip_folder(str(tmp_path), index='ndvi', wavelengths_mat=wl,
                         threshold_mode='manual', threshold_value=0.25,
                         min_area=50, crop_size=15, qc_enable=True,
                         qc_mode='nir_threshold', qc_nir_min=0.75)
    assert len(next(iter(result.values()))) == 1


def test_augmented_cubes_and_scaling_consistency(tmp_path):
    patch = (np.arange(400).reshape(20, 20).astype(np.float32)+1) / 400
    cube = np.stack([patch, 2 * patch, 4 * patch], axis=-1)
    write_envi(str(tmp_path/'leaf'), cube, wavelengths=np.array([550.,660.,850.]))
    result = augment_folder(str(tmp_path), num_aug=2, flip=True,
                            rotate=(-10,10), shear=(-6,6), seed=123)
    assert len(result) == 1
    hdrs = sorted((tmp_path/'augmented_hypercubes').glob('*.hdr'))
    assert len(hdrs) == 2
    for hdr in hdrs:
        arr,_ = read_envi(str(hdr))
        assert arr.shape == cube.shape
        np.testing.assert_allclose(arr[...,1], 2 * arr[...,0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(arr[...,2], 4 * arr[...,0], rtol=1e-5, atol=1e-6)


def test_calibration_deduplicates_hdr_img(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, 'INDEX_IFOV', slice(0, 40))
    monkeypatch.setattr(calibration, 'INDEX_PLANT_R', slice(5, 55))
    rng = np.random.default_rng(4)
    r = rng.uniform(0.35, 0.5, (60, 120, 12)).astype(np.float32)
    r[20:40, :, :] = rng.uniform(0.9, 1.0, (20, 120, 12))
    f = rng.uniform(0.2,0.4,(60,120,12)).astype(np.float32)
    dark = rng.uniform(0.01,0.02,(20,120,12)).astype(np.float32)
    wavelengths = np.linspace(398,1011,12)
    for stem,rcube,fcube in [('S1',r,f), ('Dark',dark,dark)]:
        write_envi(str(tmp_path/f'{stem}_R'), rcube, wavelengths=wavelengths)
        write_envi(str(tmp_path/f'{stem}_F'), fcube, wavelengths=wavelengths)
    results = calibrate_folder(str(tmp_path), str(tmp_path/'Dark'),
                               spectral_bin=3, spatial_bin=3)
    assert len(results) == 1
    assert (tmp_path/'S1_R.mat').exists() and (tmp_path/'S1_F.mat').exists()
    mat=loadmat(tmp_path/'S1_R.mat')
    assert mat['R_plant'].shape[-1] == 4
    np.testing.assert_allclose(mat['wavelength'].ravel(), wavelengths.reshape(4,3).mean(axis=1))
