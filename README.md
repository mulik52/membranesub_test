# Membrane Bilayer Subtraction

A Python toolset for subtracting membrane bilayer signals from CryoEM micrographs based on pixel density histograms. This effectively suppresses strong membrane signals while preserving background noise characteristics, centered around the global image mean.

## Features

- **Histogram-based Subtraction**: Uses pixel intensity histograms from masked regions to determine subtraction values.
- **Global Mean Centering**: Ensures subtracted regions match the global background intensity.
- **Batch Processing**: Automates processing of large datasets.
- **GPU Acceleration**: Optional support for NVIDIA GPUs via `cupy`.

## Installation

1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: For GPU support, install `cupy` appropriate for your CUDA version (e.g., `pip install cupy-cuda11x`).*

## Usage

### Single Image Subtraction

Use `membrane_subtraction.py` to process a single micrograph.

```bash
python membrane_subtraction.py \
    --input input.mrc \
    --mask mask.mrc \
    --output output.mrc \
    --bins 40 \
    --strength 1.0
```

**Arguments:**
- `--input`, `-i`: Path to input MRC file.
- `--mask`, `-m`: Path to binary mask MRC file (1=membrane, 0=background).
- `--output`, `-o`: Path to save output MRC.
- `--bins`, `-b`: Number of histogram bins (default: 40).
- `--strength`, `-s`: Subtraction strength factor 0.0-1.0 (default: 1.0).
- `--gpu`: Enable GPU acceleration.

### Batch Processing

Use `batch_process.py` to process a directory of micrographs.

```bash
python batch_process.py \
    --dir /path/to/micrographs \
    --mask-suffix "_mask.mrc" \
    --jobs 4
```

**Arguments:**
- `--dir`, `-d`: Directory containing input `.mrc` files.
- `--mask-suffix`: Suffix to find corresponding mask files (e.g., for `image.mrc`, looks for `image_mask.mrc`).
- `--output-suffix`: Suffix for output files (default: `_subtr.mrc`).
- `--jobs`, `-j`: Number of parallel CPU jobs.
- `--gpu`: Enable GPU acceleration (Recommended: set `--jobs 1` to avoid OOM).

## Algorithm Details

1. **Masking**: Identifies pixels falling within the provided binary mask.
2. **Histogram**: Computes intensity histogram of masked pixels.
3. **Binning**: Assigns each masked pixel to a bin and calculates the mean intensity of that bin.
4. **Global Mean**: Calculates the mean intensity of the entire original image.
5. **Subtraction**:
   $$
   P_{new} = P_{old} - (Mean_{bin} - Mean_{global}) \times Strength
   $$
   This transformation shifts the membrane pixel values towards the global image mean.

## License

[MIT](LICENSE)
