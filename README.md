<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="MVOS_HSI-white.png">
    <source media="(prefers-color-scheme: light)" srcset="MVOS_HSI-DARK.png">
    <img src="MVOS_HSI-DARK.png" alt="MVOS_HSI logo" width="280">
  </picture>

  <h1>MVOS_HSI</h1>
  <p><strong>An open-source Python library for preprocessing agricultural hyperspectral imagery.</strong></p>

  <a href="https://pypi.org/project/mvos-hsi/"><img src="https://img.shields.io/pypi/v/mvos-hsi.svg" alt="Latest PyPI version"></a>
  <a href="https://pypi.org/project/mvos-hsi/"><img src="https://img.shields.io/badge/Python-%3E%3D3.9-blue.svg" alt="Python 3.9 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</div>

MVOS_HSI provides a reproducible workflow for preparing leaf-level hyperspectral imaging (HSI) data for analysis and machine learning. It supports radiometric calibration of paired ENVI acquisitions, vegetation-index-based segmentation, leaf hypercube extraction, optional spectral quality control, spatial augmentation, and spectral visualization.

**Workflow:** Raw ENVI cubes → calibration → vegetation-index segmentation → leaf clipping → optional quality control → augmentation and spectral visualization.

Developed by the [Machine Vision and Optical Sensor (MVOS) Laboratory](https://github.com/MVOSlab-sdstate) at South Dakota State University.

## Features

| Module | Capabilities |
| --- | --- |
| **Calibration** | Process paired reflectance (`_R`) and fluorescence (`_F`) ENVI cubes with dark references, spectral binning, spatial binning, and MATLAB `.mat` output. |
| **Leaf clipping** | Segment plant regions using NDVI, CI-RedEdge, or GCI; apply automatic Otsu or manual thresholds; export fixed-size or tight leaf hypercubes. |
| **Spectral quality control** | Filter candidate leaves using relative spectral checks (`NIR > Red`, optionally `Green > Red`) or a user-adjustable minimum NIR value. |
| **Augmentation** | Apply flips, rotations, shear, and scaling consistently across all spectral bands, with an optional random seed. |
| **Spectral plotting** | Visualize pixel spectra, ROI-average spectra, leaf-center spectra, and comparisons across leaves or samples. |
| **ENVI support** | Read ENVI `.hdr`/`.img` cubes in BIL, BIP, or BSQ layout and write float32 ENVI leaf cubes. |

MVOS_HSI can be used from the command line or imported into Python scripts and notebooks.

## Installation

Python **3.9 or newer** is required.

```bash
python -m pip install --upgrade mvos_hsi
```

Verify the installation:

```bash
mvos-hsi --help
```

Dependencies include NumPy, SciPy, scikit-image, OpenCV, and Matplotlib. ENVI I/O and spatial augmentation are implemented without requiring the legacy `spectral` or `imgaug` packages.

## Input data

The calibration workflow uses paired reflectance and fluorescence ENVI files, plus matching dark-reference files. For example:

```text
dataset/
├── Sample01_R.hdr
├── Sample01_R.img
├── Sample01_F.hdr
├── Sample01_F.img
├── Dark_R.hdr
├── Dark_R.img
├── Dark_F.hdr
├── Dark_F.img
└── data_uf.mat        # optional wavelength reference
```

Here, `Dark` is the shared *file stem* for `Dark_R` and `Dark_F`, not a required folder name. A wavelength vector can be supplied from a MATLAB file (variable `wavelength`), a CSV file, or the wavelength metadata stored in a calibrated MAT file. Spectral wavelengths are aligned when band binning changes the cube's band count.

## Quick start: Command line

The examples below use Windows paths and single-line commands that work in PowerShell. Replace them with your dataset paths.

### 1. Calibrate raw ENVI files

```powershell
mvos-hsi calibration folder --folder "C:\path\to\dataset" --dark "C:\path\to\dataset\Dark" --k 3 --spatial 3
```

This processes matching `_R` and `_F` sample pairs and writes calibrated `<sample>_R.mat` and `<sample>_F.mat` files. `--k` controls spectral binning; `--spatial` controls binning along the sample dimension.

### 2. Segment and clip leaves

```powershell
mvos-hsi clipping folder --folder "C:\path\to\dataset" --index ndvi --wavelengths-mat "C:\path\to\dataset\data_uf.mat" --threshold-mode auto --crop-mode square --crop-size 30
```

Supported vegetation indices are `ndvi`, `ciredge`, and `gci`. For clipping, you can choose Otsu thresholding (`--threshold-mode auto`) or a user-specified threshold (`--threshold-mode manual --threshold-value 0.35`). `--crop-mode square` produces fixed-size crops; `--crop-mode tight` follows each candidate's bounding box.

Clipped hypercubes are saved under `clipped_hypercubes/` as ENVI `.hdr`/`.img` pairs.

### 3. Optional spectral quality control

**Relative spectral QC** (default QC method) keeps candidates whose center-region mean spectrum meets `NIR > Red` and `Green > Red`:

```powershell
mvos-hsi clipping folder --folder "C:\path\to\dataset" --index ndvi --wavelengths-mat "C:\path\to\dataset\data_uf.mat" --qc --qc-roi 5 --qc-print
```

To use the `NIR > Red` check alone, add `--qc-no-green`.

**Adjustable NIR threshold QC** lets users choose a minimum NIR value, such as `0.15`:

```powershell
mvos-hsi clipping folder --folder "C:\path\to\dataset" --index ndvi --wavelengths-mat "C:\path\to\dataset\data_uf.mat" --qc --qc-mode nir_threshold --qc-nir-min 0.15 --qc-print
```

QC evaluates the mean spectrum of a centered region (`--qc-roi 5` means a 5 × 5 pixel region). `--qc-print` reports the spectral values and each **KEEP/REJECT** decision. Rejected candidates are retained in `clipped_hypercubes/rejected_qc/` for review. QC is optional; omit `--qc` to keep all segmentation candidates.

The default wavelength targets are approximately 550 nm (green), 660 nm (red), and 850 nm (NIR). The absolute NIR threshold should be chosen for the reflectance or intensity scale of the dataset; the relative rules do not need an absolute cutoff. Both approaches are simple spectral heuristics rather than a learned leaf classifier.

### 4. Augment clipped hypercubes

```powershell
mvos-hsi augmentation folder --folder "C:\path\to\dataset\clipped_hypercubes" --num 3 --flip --rotate -10 10 --shear -16 16 --seed 42
```

This creates three spatially augmented versions of each input cube. The same spatial transform is applied to every spectral band. Results are saved in `augmented_hypercubes/`.

### 5. Plot spectral profiles

Plot the center spectra for selected leaves:

```powershell
mvos-hsi plotting leaf --clipped-dir "C:\path\to\dataset\clipped_hypercubes" --stem Sample01 --leaf 1 2 --wavelengths-mat "C:\path\to\dataset\data_uf.mat"
```

Compare leaves across different samples:

```powershell
mvos-hsi plotting leaf-multi --clipped-dir "C:\path\to\dataset\clipped_hypercubes" --item Sample01:1 --item Sample02:2 --wavelengths-mat "C:\path\to\dataset\data_uf.mat"
```

Other plotting commands include `mvos-hsi plotting pixel` and `mvos-hsi plotting roi`. Use `--save "C:\path\to\spectrum.png" --no-show` to save plots directly.

Run `mvos-hsi <module> <command> --help` to see all available options.

## Python API

All major operations are also available as Python functions:

```python
from pathlib import Path
import mvos_hsi

folder = Path(r"C:\path\to\dataset")
wavelengths = str(folder / "data_uf.mat")

# Calibrate all matching ENVI pairs.
mvos_hsi.calibrate_folder(
    folder=str(folder),
    dark_base=str(folder / "Dark"),
    spectral_bin=3,
    spatial_bin=3,
)

# Create NDVI-based leaf cubes with relative spectral QC.
mvos_hsi.clip_folder(
    folder=str(folder),
    index="ndvi",
    wavelengths_mat=wavelengths,
    threshold_mode="auto",
    crop_mode="square",
    crop_size=30,
    qc_enable=True,
    qc_mode="relative",
    qc_require_green=True,
    qc_roi=5,
    qc_print=True,
)

# Augment accepted leaf cubes.
mvos_hsi.augment_folder(
    folder=str(folder / "clipped_hypercubes"),
    num_aug=3,
    flip=True,
    rotate=(-10, 10),
    shear=(-16, 16),
    seed=42,
)
```

Additional public functions include `calibrate`, `clip_sample`, `augment_image`, `augment_classes`, `plot_pixel`, `plot_roi`, `plot_leaf_center`, and `plot_leaf_centers_multi`.

## Outputs

| Step | Typical result |
| --- | --- |
| Calibration | `Sample01_R.mat` containing `R_plant`; `Sample01_F.mat` containing `F_plant` |
| Leaf clipping | `clipped_hypercubes/Sample01_leaf1.hdr` and `.img` |
| Rejected candidates (when QC is enabled) | `clipped_hypercubes/rejected_qc/Sample01_leaf2.hdr` and `.img` |
| Augmentation | `clipped_hypercubes/augmented_hypercubes/Sample01_leaf1_aug1.hdr` and `.img` |
| Plotting | Interactive Matplotlib plots or exported images |

### Implementation notes

- The supplied calibration workflow follows the MVOS acquisition geometry, including sensor-specific white-reference selection and cropping regions. Other camera configurations may require adapting the calibration parameters or preprocessing approach.
- Matching reflectance and dark-reference acquisitions are important for consistent calibrated outputs.
- Wavelength-aware indices and QC require appropriate wavelength metadata. When native wavelengths are provided for spectrally binned data, wavelengths are averaged consistently with the binning factor.
- Spectral QC decisions are intended to assist dataset curation; visual review of representative accepted and rejected clips is useful for new datasets.

## Research paper and citation

If you use MVOS_HSI in your research, please cite:

> Aggarwal, R., Joshi, K., Yadav, P. K., Qin, J., Burks, T. F., & Kim, M. S. (2026). *MVOS_HSI: A Python Library for Preprocessing Agricultural Crop Hyperspectral Data*. arXiv:2604.07656. https://arxiv.org/abs/2604.07656

```bibtex
@misc{aggarwal2026mvos_hsi,
  title        = {MVOS_HSI: A Python Library for Preprocessing Agricultural Crop Hyperspectral Data},
  author       = {Aggarwal, Rishik and Joshi, Krisha and Yadav, Pappu Kumar and Qin, Jianwei and Burks, Thomas F. and Kim, Moon S.},
  year         = {2026},
  eprint       = {2604.07656},
  archivePrefix = {arXiv},
  primaryClass = {cs.SE},
  url          = {https://arxiv.org/abs/2604.07656}
}
```

## Development and testing

To work with the source code, clone the repository and install it in editable mode:

```bash
git clone https://github.com/MVOSlab-sdstate/mvos_hsi.git
cd mvos_hsi
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

The test suite uses synthetic ENVI and hyperspectral data. For sensor-specific scientific validation, compare calibration, clipping, and QC outputs against representative real acquisitions.

## Project links

- **Source code:** https://github.com/MVOSlab-sdstate/mvos_hsi
- **PyPI:** https://pypi.org/project/mvos-hsi/
- **Paper:** https://arxiv.org/abs/2604.07656
- **Issues and suggestions:** https://github.com/MVOSlab-sdstate/mvos_hsi/issues

## License

MVOS_HSI is released under the **MIT License**. See the [LICENSE](https://github.com/MVOSlab-sdstate/mvos_hsi/blob/main/LICENSE) for details.
