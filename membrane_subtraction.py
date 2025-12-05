#!/usr/bin/env python3
import argparse
import sys
import os
import time
import numpy as np
import mrcfile

def log(msg):
    print(f"[MembraneSubtraction] {msg}")

def get_compute_backend(use_gpu):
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

def process_membrane_subtraction(input_path, mask_path, output_path, bins=40, strength=1.0, use_gpu=False):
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
        # We need bin edges. 
        # range=(min, max) is good, or auto.
        # Let's use the min/max of the masked region.
        p_min = float(xp.min(masked_pixels))
        p_max = float(xp.max(masked_pixels))
        
        log(f"Computing histogram with {bins} bins for value range [{p_min:.4f}, {p_max:.4f}]")
        
        # Compute histogram
        # xp.histogram returns (hist_counts, bin_edges)
        hist_counts, bin_edges = xp.histogram(masked_pixels, bins=bins, range=(p_min, p_max))
        
        # We need the MEAN value for each bin.
        # The standard histogram gives counts. To get mean, we can sum values in each bin and divide by count.
        # A vectorized way to do 'mean per bin': digitize.
        
        # Identify which bin each pixel belongs to
        # bin_edges has length bins+1.
        # digitize returns indices 1..bins (0 for < min, bins+1 for > max)
        # constrained to 1..bins because we used min/max
        
        log("Binning pixels...")
        pixel_bin_indices = xp.digitize(masked_pixels, bin_edges)
        
        # Handle edge case where value == max, digitize might return bins+1 depending on right=False/True
        # numpy.digitize: bins[i-1] <= x < bins[i] (default right=False)
        # If x == p_max, it might fall into the last bin or next one.
        # Let's clamp indices to be 0 to bins-1 for array lookup
        
        # Actually, simpler approach for "Mean of each bin":
        # We calculate it once.
        bin_means = xp.zeros(bins, dtype=xp.float32)
        
        # This loop might be slow if done in python, but bins is small (40).
        # But we need sum of pixels in each bin.
        
        # To make it fully vectorized/fast without python loops over pixels:
        # We can use bincount to sum values and counts.
        # pixel_bin_indices will be our group ids.
        # We need indices to be 0..bins-1
        
        # digitize returns 1 for range [bins[0], bins[1]).
        # Shift by -1 to get 0-indexed.
        pixel_bin_indices_0 = pixel_bin_indices - 1
        
        # Clip to ensure safety [0, bins-1]
        pixel_bin_indices_0 = xp.clip(pixel_bin_indices_0, 0, bins - 1)
        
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
        
        # Calculate the correction value for each bin
        # We want: NewPixel = Pixel - (BinMean - GlobalMean) * Strength
        # So correction = (BinMean - GlobalMean) * Strength
        
        if strength != 0:
            log(f"Subtracting (BinMean - GlobalMean) with strength {strength}")
            
            # Create a lookup array where index i -> correction value
            correction_table = (bin_means - global_mean) * strength
            
            # Get correction for each pixel
            pixel_corrections = correction_table[pixel_bin_indices_0]
            
            # Apply subtraction
            device_data[binary_mask] -= pixel_corrections
            
    # 5. Save output
    if xp != np:
        final_data = device_data.get() # Pull from GPU
    else:
        final_data = device_data
        
    log(f"Saving output to: {output_path}")
    with mrcfile.new(output_path, overwrite=True) as mrc:
        mrc.set_data(final_data)
        # Preserve voxel size
        mrc.voxel_size = voxel_size

    log("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Subtract membrane signal usually bilayer based on histogram binning.")
    parser.add_argument("--input", "-i", required=True, help="Input MRC file")
    parser.add_argument("--mask", "-m", required=True, help="Binary mask MRC file")
    parser.add_argument("--output", "-o", required=True, help="Output MRC file")
    parser.add_argument("--bins", "-b", type=int, default=40, help="Number of histogram bins (default: 40)")
    parser.add_argument("--strength", "-s", type=float, default=1.0, help="Subtraction strength 0.0-1.0 (default: 1.0)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (cupy) if available")

    args = parser.parse_args()
    
    process_membrane_subtraction(
        args.input,
        args.mask,
        args.output,
        bins=args.bins,
        strength=args.strength,
        use_gpu=args.gpu
    )
