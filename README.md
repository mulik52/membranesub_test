# Membrane Bilayer Subtraction

A Python toolset for subtracting membrane bilayer signals from CryoEM micrographs based on pixel density histograms. This effectively suppresses strong membrane signals while preserving background noise characteristics, centered around the global image mean.

## Features

- **Histogram-based Subtraction**: Uses pixel intensity histograms from masked regions to determine subtraction values.
- **Global Mean Centering**: Ensures subtracted regions match the global background intensity.
- **Outlier Rejection**: Excludes top/bottom 1% of pixels from bin definitions to improve robustness.
- **Edge Randomization Ramp**: Stochastic probability filter at mask edges to blend subtraction seamlessly.
- **Intensity Probability Filter**: Probabilistic filter that preferentially subtracts darker pixels (likely membrane) over brighter signals.
- **Batch Processing**: Automates processing of large datasets.
- **GPU Acceleration**: Optional support for NVIDIA GPUs via `cupy` and `cupyx`.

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
    --strength 1.0 \
    --ramp 10 \
    --intensity-filter
```

**Arguments:**
- `--input`, `-i`: Path to input MRC file.
- `--mask`, `-m`: Path to binary mask MRC file (1=membrane, 0=background).
- `--output`, `-o`: Path to save output MRC.
- `--bins`, `-b`: Number of histogram bins (default: 40).
- `--strength`, `-s`: Subtraction strength factor 0.0-1.0 (default: 1.0).
- `--ramp`, `-r`: Width in pixels for edge stochastic filter. Linearly scales replacement probability from 0 (at edge) to 1 (at ramp distance).
- `--intensity-filter`: Enable probability filter based on intensity bins (Bin 0/Dark = 100% prob, Bin N/Bright = 10% prob).
- `--gpu`: Enable GPU acceleration (requires `cupy`).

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

1. **Masking & Outliers**: 
   - Identifies pixels within the binary mask.
   - Calculates 1st and 99th percentiles of intensity to define histogram range, assigning outliers to the nearest bin.
2. **Histogram**: 
   - Computes intensity histogram of masked pixels within valid range.
3. **Binning**: 
   - Assigns each masked pixel to a bin and calculates the mean intensity of that bin (`Mean_bin`).
4. **Correction Calculation**:
   $$
   Correction = (Mean_{bin} - Mean_{global}) \times Strength
   $$
5. **Probabilistic Filtering** (Optional):
   - **Intensity Filter**: Assigns retention probability $P_{int}$ linearly from 1.0 (darkest bin) to 0.1 (brightest bin).
   - **Edge Ramp**: Assigns probability $P_{ramp}$ based on distance $d$ from mask edge: $P_{ramp} = \min(1, d / RampWidth)$.
   - **Combination**: If both are active, $P_{ramp}$ overrides $P_{int}$ within the ramp region ($d \le RampWidth$).
   - A random value $R \in [0,1]$ is generated for each pixel. Correction is applied if $R < P$.
6. **Subtraction**:
   $$
   P_{new} = P_{old} - Correction
   $$

## License

[MIT](LICENSE)
