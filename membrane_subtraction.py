#!/usr/bin/env python3
"""
Membrane Bilayer Subtraction Tool

This script subtracts membrane bilayer signals from CryoEM micrographs using a histogram-based
intensity binning approach. It identifies membrane regions via a binary mask, calculates
pixel intensity statistics, and applies a subtraction correction centered around the global image mean.

Key Features:
- Histogram-based binning with outlier rejection (1st-99th percentile).
- Global mean centering to prevent dark artifacts.
- GPU acceleration via CuPy/Cupyx.
- Batch processing support.
- Advanced filtering:
    - Edge Ramp: Stochastic linear probability ramp at mask edges.
    - Intensity Filter: Probabilistic retention based on pixel intensity (darker = kept).
"""

import argparse
import sys
import os
import time
import numpy as np
import mrcfile

# Optional imports for plotting and GPU
# matplotlib imported lazily
# cupy/cupyx imported lazily

def log(msg):
    """Print a message with a prefix."""
    print(f"[MembraneSubtraction] {msg}")

def get_compute_backend(use_gpu):
    """
    Selects the compute backend (numpy or cupy).
    
    Args:
        use_gpu (bool): If True, attempts to import cupy.
        
    Returns:
        module: numpy or cupy module.
    """
    if use_gpu:
        try:
            import cupy as cp
            log("Using GPU backend (cupy).")
            return cp
        except ImportError:
            log("Warning: Cupy not found. Falling back to NumPy.")
            return np
    else:
        log("Using CPU backend (numpy).")
        return np

def process_membrane_subtraction(input_path, mask_path, output_path, bins=40, strength=1.0, ramp=0.0, intensity_filter=False, use_gpu=False):
    """
    Main processing function for membrane subtraction.
    
    Args:
        input_path (str): Path to input MRC file.
        mask_path (str): Path to binary mask MRC file.
        output_path (str): Path to save processed MRC.
        bins (int): Number of histogram bins for intensity analysis.
        strength (float): Factor to scale the subtraction (0.0 - 1.0).
        ramp (float): Width in pixels for stochastic edge probability ramp.
        intensity_filter (bool): If True, applies probabilistic filter favoring dark pixels.
        use_gpu (bool): If True, enables GPU acceleration.
    """
    xp = get_compute_backend(use_gpu)
    
    # 1. Load Data
    log(f"Loading input: {input_path}")
    with mrcfile.open(input_path, mode='r') as mrc:
        data = mrc.data.copy()
        voxel_size = mrc.voxel_size
    
    log(f"Loading mask: {mask_path}")
    with mrcfile.open(mask_path, mode='r') as mrc:
        mask = mrc.data.copy()

    # Move to GPU if needed
    if xp == np:
        device_data = data
        device_mask = mask
    else:
        device_data = xp.asarray(data)
        device_mask = xp.asarray(mask)

    # 2. Extract masked pixels
    # Ensure mask is binary or treat > 0.5 as 1
    # We assume mask is congruent with data shape
    if device_data.shape != device_mask.shape:
        raise ValueError(f"Shape mismatch: Input {device_data.shape} vs Mask {device_mask.shape}")

    # Create boolean mask
    binary_mask = device_mask > 0.5
    
    if not xp.any(binary_mask):
        log("Warning: Mask is empty. No subtraction performed.")
        processed_data = device_data
    else:
        masked_pixels = device_data[binary_mask]
        
        # 3. Compute Histogram
        # User requested: Exclude top/bottom 1% of pixels from bin definitions (outliers).
        # These outliers will be assigned to the first/last bins.

        p_min_real = float(xp.min(masked_pixels))
        p_max_real = float(xp.max(masked_pixels))
        
        # Calculate 1st and 99th percentiles
        p_1 = float(xp.percentile(masked_pixels, 1))
        p_99 = float(xp.percentile(masked_pixels, 99))
        
        log(f"Pixel value range: [{p_min_real:.4f}, {p_max_real:.4f}]")
        log(f"Histogram range (1%-99%): [{p_1:.4f}, {p_99:.4f}]")
        
        # Compute histogram using the percentile range
        # Values outside this range will not be counted in 'hist_counts' returned by histogram
        # but we handle them in digitize.
        hist_counts, bin_edges = xp.histogram(masked_pixels, bins=bins, range=(p_1, p_99))
        
        # We need the MEAN value for each bin.
        # The standard histogram gives counts. To get mean, we can sum values in each bin and divide by count.
        # A vectorized way to do 'mean per bin': digitize.
        
        # Identify which bin each pixel belongs to
        # bin_edges has length bins+1.
        # digitize returns indices:
        # 0: x < bin_edges[0]  (Bottom 1% outliers)
        # 1..bins: Within range
        # bins+1: x >= bin_edges[-1] (Top 1% outliers)
        
        log("Binning pixels...")
        pixel_bin_indices = xp.digitize(masked_pixels, bin_edges)
        
        # Shift by -1 to get 0-indexed.
        # 0 -> -1 (Underflow)
        # 1 -> 0 (First bin)
        # bins -> bins-1 (Last bin)
        # bins+1 -> bins (Overflow)
        pixel_bin_indices_0 = pixel_bin_indices - 1
        
        # Clip to assign outliers to first and last bins
        # Values < p_1 (index -1) become 0
        # Values > p_99 (index bins) become bins-1
        pixel_bin_indices_0 = xp.clip(pixel_bin_indices_0, 0, bins - 1)
        
        bin_means = xp.zeros(bins, dtype=xp.float32)
        
        # Sum of weights (pixel values) per bin
        bin_sums = xp.bincount(pixel_bin_indices_0, weights=masked_pixels, minlength=bins)
        # Count per bin
        bin_counts = xp.bincount(pixel_bin_indices_0, minlength=bins)
        
        # Avoid divide by zero
        valid_bins = bin_counts > 0
        bin_means[valid_bins] = bin_sums[valid_bins] / bin_counts[valid_bins]
        
        # 4. Subtract
        # User requested: Subtract (BinMean - GlobalMean) * Strength
        # This centers the subtracted region around the Global Mean.
        
        global_mean = float(xp.mean(device_data))
        log(f"Global image mean: {global_mean:.4f}")

        # Calculate standard deviation per bin for plotting
        # We need to iterate or use advanced vectorization. For 40 bins, a loop is fine.
        bin_stds = xp.zeros(bins, dtype=xp.float32)
        
        # We need to compute std dev. 
        # Since we already have indices, let's just do it.
        # Note: cupy/numpy handling
        log("Computing bin statistics...")
        for b in range(bins):
            # indices are 0..bins-1
            mask_b = (pixel_bin_indices_0 == b)
            if xp.any(mask_b):
                bin_pixels = masked_pixels[mask_b]
                bin_stds[b] = xp.std(bin_pixels)
            else:
                bin_stds[b] = 0.0

        # Calculate the correction value for each bin
        # We want: NewPixel = Pixel - (BinMean - GlobalMean) * Strength
        # So correction = (BinMean - GlobalMean) * Strength
        
        if strength != 0:
            log(f"Preparing subtraction with strength {strength}")
            
            # Create a lookup array where index i -> correction value
            correction_table = (bin_means - global_mean) * strength
            
            # Get base correction for each pixel
            pixel_corrections = correction_table[pixel_bin_indices_0]
            
            # --- Probability Filtering Logic ---
            # We will calculate a keep_probability for each pixel.
            # Default is 1.0
            keep_probs = xp.ones(masked_pixels.shape, dtype=xp.float32)
            
            # Flag to check if we need to do any filtering
            filtering_active = False

            # 1. Intensity Probability Filter
            if intensity_filter:
                log("Applying intensity probability filter (1.0 -> 0.1)...")
                filtering_active = True
                
                # Bin 0 -> Prob 1.0
                # Bin N-1 -> Prob 0.1
                # Linear interpolation
                # Slope = (0.1 - 1.0) / (bins - 1)
                # Prob = 1.0 + Index * Slope
                if bins > 1:
                    slope = (0.1 - 1.0) / (bins - 1)
                    intensity_probs = 1.0 + (pixel_bin_indices_0.astype(xp.float32) * slope)
                else:
                    intensity_probs = xp.ones_like(keep_probs) * 1.0 # Fallback
                
                keep_probs = intensity_probs
                
            # 2. Edge Probability Ramp (Overrides Intensity inside ramp)
            if ramp > 0:
                log(f"Applying edge probability ramp of {ramp} pixels...")
                filtering_active = True
                
                try:
                    # 2a. Calculate Distance Transform
                    # We need distances for every pixel in 'masked_pixels'.
                    # This requires the 3D distance map.
                    
                    dist_map = None
                    
                    # GPU Path
                    if xp != np:
                        try:
                            from cupyx.scipy.ndimage import distance_transform_edt
                            dist_map = distance_transform_edt(binary_mask)
                        except ImportError:
                            pass # Fallback to CPU

                    # CPU Path with Bounding Box
                    if dist_map is None:
                        from scipy.ndimage import distance_transform_edt
                        
                        if xp != np:
                            full_mask = binary_mask.get()
                        else:
                            full_mask = binary_mask
                        
                        coords = np.argwhere(full_mask)
                        if coords.size > 0:
                            min_coords = coords.min(axis=0)
                            max_coords = coords.max(axis=0) + 1
                            
                            # Pad to ensure boundary 0s are included
                            pad = int(ramp) + 2
                            slices = tuple(slice(max(0, c_min - 1), min(s, c_max + 2)) 
                                         for c_min, c_max, s in zip(min_coords, max_coords, full_mask.shape))
                            
                            cropped_mask = full_mask[slices]
                            cropped_dist = distance_transform_edt(cropped_mask)
                            
                            full_dist_map = np.zeros_like(full_mask, dtype=np.float32)
                            full_dist_map[slices] = cropped_dist
                            
                            if xp != np:
                                dist_map = xp.asarray(full_dist_map)
                            else:
                                dist_map = full_dist_map
                        else:
                            dist_map = xp.zeros_like(binary_mask, dtype=xp.float32)
                    
                    # 2b. Extract distances for masked pixels
                    # We can use boolean indexing to extract 1D distances corresponding to masked_pixels
                    pixel_dists = dist_map[binary_mask]
                    
                    # 2c. Calculate Ramp Probabilities
                    # Prob = dist / ramp, clipped to 1.0
                    ramp_probs = xp.clip(pixel_dists / ramp, 0.0, 1.0)
                    
                    # 2d. Apply Override Logic
                    # Logic Breakdown:
                    # - "Intensity Filter" sets a baseline probability (keep_probs) based on pixel value (Dark=1.0, Bright=0.1).
                    # - "Ramp Filter" defines a transition zone near the mask edge.
                    # - Requirement: "for pixels within the ramp, ramp flag will override."
                    #
                    # Implementation:
                    # - in_ramp_mask identifies pixels within distance 'ramp' from the edge.
                    # - For these pixels, we enforce the ramp probability (0.0 at edge -> 1.0 at ramp distance).
                    # - Outside the ramp, we respect the Intensity Filter (if active) or default (1.0).
                    
                    in_ramp_mask = pixel_dists <= ramp
                    
                    # Vectorized override:
                    # Where in_ramp_mask is True, replace keep_probs with ramp_probs.
                    keep_probs[in_ramp_mask] = ramp_probs[in_ramp_mask]

                except ImportError:
                    log("Warning: scipy not found. Skipping ramp filter.")
                except Exception as e:
                    log(f"Error computing ramp: {e}. Skipping.")

            # --- Apply Filtering ---
            if filtering_active:
                # Generate random numbers for each pixel
                if xp != np:
                    random_vals = xp.random.random_sample(keep_probs.shape, dtype=xp.float32)
                else:
                    rng = np.random.default_rng()
                    random_vals = rng.random(keep_probs.shape, dtype=np.float32)
                
                # Keep if Random < Probability
                keep_mask = random_vals < keep_probs
                
                # Update corrections: Zero out those we don't keep
                # We do this by multiplying corrections by the boolean mask (or setting to 0)
                pixel_corrections[~keep_mask] = 0.0
                
                n_kept = int(xp.sum(keep_mask))
                n_total = keep_probs.size
                log(f"Probabilistic filter kept {n_kept} / {n_total} pixels ({(n_kept/n_total)*100:.1f}%)")

            # Apply subtraction
            device_data[binary_mask] -= pixel_corrections
            
    # 5. Save output
    if xp != np:
        final_data = device_data.get() # Pull from GPU
        final_means = bin_means.get()
        final_stds = bin_stds.get()
        final_edges = bin_edges.get()
    else:
        final_data = device_data
        final_means = bin_means
        final_stds = bin_stds
        final_edges = bin_edges
        
    log(f"Saving output to: {output_path}")
    with mrcfile.new(output_path, overwrite=True) as mrc:
        mrc.set_data(final_data)
        # Preserve voxel size
        mrc.voxel_size = voxel_size

    # 6. Plotting
    try:
        import matplotlib.pyplot as plt
        
        plot_path = os.path.splitext(output_path)[0] + "_plot.png"
        log(f"Generating plot: {plot_path}")
        
        plt.figure(figsize=(10, 6))
        
        # Plot Histogram of masked pixels
        # If we are on GPU, we need to pull masked_pixels to CPU for matplotlib hist if not using pre-computed
        if xp != np:
            pixels_for_plot = masked_pixels.get()
        else:
            pixels_for_plot = masked_pixels
            
        plt.hist(pixels_for_plot, bins=bins, range=(p_1, p_99), color='gray', alpha=0.5, label='Pixel Intensity Hist')
        
        # Overlay Bins and Stds
        # We have bin edges. Center of bin is (edge[i] + edge[i+1])/2
        bin_centers = (final_edges[:-1] + final_edges[1:]) / 2
        
        # Normalize means/stds to plot on top?
        # Or just plot them on a secondary axis?
        # Usually user wants to see the spread.
        # Let's plot error bars at the mean locations?
        # But wait, the histogram X axis is Intensity. Y axis is Count.
        # Bin Mean Calculation: The "mean of the bin" should be very close to the geometric center of the bin if distribution is flat, 
        # but standard deviation tells us about the width of the bin?
        # Actually user asked for "standard deviations of pixels within each bin".
        # If bins are small, std dev might be small (uniform distribution width).
        # If bins are large, std dev approaches bin width.
        
        # Let's actally plot:
        # X Axis = Bin Center Intensity
        # Y Axis = Count
        # And maybe show the Std Dev as a horizontal error bar on the bin?
        
        # Alternative interpretation: User wants to see the Mean Intensity vs Bin Index?
        # "Histogram of pixel values... then split into 40 bins... then for each pixel subtract average value"
        # The histogram bins are defined by Intensity.
        # The "Mean value for that histogram bin" is basically the Bin Center Intensity (weighted by actual pixels).
        
        # Let's plot:
        # 1. Histogram (Counts vs Intensity)
        # 2. Vertical lines for Bin Means (which we used for subtraction) - they should align with X axis.
        # 3. Horizontal bars for Std Dev around those Means?
        
        # Actually, let's keep it simple.
        # Plot the histogram.
        # Plot the Bin Means as points on the X axis, with error bars = Std Dev.
        # To make them visible, we can plot them at an arbitrary Y height (e.g., half max count).
        
        counts, _ = np.histogram(pixels_for_plot, bins=bins, range=(p_1, p_99))
        max_count = np.max(counts)
        
        plt.errorbar(final_means, [max_count/2]*bins, xerr=final_stds, fmt='o', color='red', label='Bin Mean ± StdDev', capsize=3)
        plt.title("Masked Pixel Intensity Histogram & Bin Statistics")
        plt.xlabel("Pixel Intensity")
        plt.ylabel("Count")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(plot_path)
        plt.close()
        
    except ImportError:
        log("Matplotlib not found. Skipping plot generation.")
    except Exception as e:
        log(f"Failed to generate plot: {e}")

    log("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Subtract membrane signal usually bilayer based on histogram binning.")
    parser.add_argument("--input", "-i", required=True, help="Input MRC file")
    parser.add_argument("--mask", "-m", required=True, help="Binary mask MRC file")
    parser.add_argument("--output", "-o", required=True, help="Output MRC file")
    parser.add_argument("--bins", "-b", type=int, default=40, help="Number of histogram bins (default: 40)")
    parser.add_argument("--strength", "-s", type=float, default=1.0, help="Subtraction strength 0.0-1.0 (default: 1.0)")
    parser.add_argument("--ramp", "-r", type=float, default=0.0, help="Ramp width in pixels for edge probability filter (default: 0 = off)")
    parser.add_argument("--intensity-filter", action="store_true", help="Apply probability filter based on intensity bins (1.0 low -> 0.1 high)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (cupy) if available")

    args = parser.parse_args()
    
    process_membrane_subtraction(
        args.input,
        args.mask,
        args.output,
        bins=args.bins,
        strength=args.strength,
        ramp=args.ramp,
        intensity_filter=args.intensity_filter,
        use_gpu=args.gpu
    )
