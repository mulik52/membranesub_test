#!/usr/bin/env python3
import argparse
import os
import glob
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

def process_file(args):
    """
    Wrapper to run the subprocess command.
    """
    infile, maskfile, outfile, script_path, bins, strength, use_gpu, python_exec = args
    
    cmd = [
        python_exec, script_path,
        "--input", infile,
        "--mask", maskfile,
        "--output", outfile,
        "--bins", str(bins),
        "--strength", str(strength)
    ]
    if use_gpu:
        cmd.append("--gpu")

    # Capture output to avoid interleaving in console
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"[OK] {os.path.basename(infile)}")
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {os.path.basename(infile)}\n{e.stderr}")
        return e.stderr

def main():
    parser = argparse.ArgumentParser(description="Batch process micrographs for membrane subtraction.")
    parser.add_argument("--dir", "-d", required=True, help="Directory containing micrographs")
    parser.add_argument("--mask-suffix", default="_mask.mrc", help="Suffix to append to input filename to find mask (or replace logical pattern)")
    parser.add_argument("--output-suffix", default="_subtr.mrc", help="Suffix for output files")
    parser.add_argument("--script", default="membrane_subtraction.py", help="Path to membrane_subtraction.py")
    parser.add_argument("--jobs", "-j", type=int, default=1, help="Number of parallel jobs (CPU only, be careful with GPU)")
    parser.add_argument("--bins", "-b", type=int, default=40)
    parser.add_argument("--strength", "-s", type=float, default=1.0)
    parser.add_argument("--gpu", action="store_true", help="Use GPU")

    args = parser.parse_args()

    # Find micrograhs
    # Assumes .mrc extension. 
    # Logic: Find all .mrc files that DO NOT end with mask_suffix or output_suffix
    
    all_files = glob.glob(os.path.join(args.dir, "*.mrc"))
    micrographs = []
    
    for f in all_files:
        if f.endswith(args.mask_suffix):
            continue
        if f.endswith(args.output_suffix):
            continue
        micrographs.append(f)
        
    micrographs.sort()
    
    tasks = []
    python_exec = sys.executable

    print(f"Found {len(micrographs)} candidate micrographs in {args.dir}")

    for input_file in micrographs:
        # Determine mask filename
        # Strategy: Input: "file.mrc" -> Mask: "file_mask.mrc"
        # Or if user says suffix is just "_mask.mrc" and input is "image.mrc", maybe they mean "image_mask.mrc"?
        # Let's assume the user naming convention: "file.mrc" -> "file_mask.mrc"
        # So we strip .mrc and add _mask.mrc
        
        base_name = os.path.splitext(input_file)[0]
        mask_file = f"{base_name}{args.mask_suffix}"
        output_file = f"{base_name}{args.output_suffix}"
        
        if not os.path.exists(mask_file):
            print(f"[SKIP] No mask found for {os.path.basename(input_file)} (Expected: {os.path.basename(mask_file)})")
            continue
            
        tasks.append((input_file, mask_file, output_file, args.script, args.bins, args.strength, args.gpu, python_exec))

    print(f"Starting processing of {len(tasks)} file pairs...")
    
    # If using GPU, we probably want sequential processing (jobs=1) unless multiple GPUs are managed.
    # Simple logic: If GPU, force jobs=1 unless user forced > 1? 
    # Let's trust the user. But warn.
    if args.gpu and args.jobs > 1:
        print("WARNING: Running multiple GPU jobs in parallel might lead to Out-Of-Memory errors.")

    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            executor.map(process_file, tasks)
    else:
        for task in tasks:
            process_file(task)

    print("Batch processing complete.")

if __name__ == "__main__":
    main()
