#!/usr/bin/env python3
"""Download bigwig files from ENCODE and FANTOM5 for PromoterAI training."""

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# Global flag for graceful shutdown
_shutdown_requested = False


def _signal_handler(signum, frame):
    """Handle interrupt signals gracefully."""
    global _shutdown_requested
    if _shutdown_requested:
        print("\nForce quit requested. Exiting immediately...")
        sys.exit(1)
    _shutdown_requested = True
    print("\nShutdown requested. Finishing current downloads and exiting...")
    print("Press Ctrl+C again to force quit.")


ENCODE_BASE_URL = "https://www.encodeproject.org/files"
FANTOM5_BASE_URL = "https://fantom.gsc.riken.jp/5/datahub/hg38/ctss"

# FANTOM5 subdirectories to search (in order of likelihood)
FANTOM5_SUBDIRS = [
    "human.tissue.hCAGE",
    "human.primary_cell.hCAGE",
    "human.cell_line.hCAGE",
    "human.timecourse.hCAGE",
    "human.fractionation.hCAGE",
    "human.primary_cell.LQhCAGE",
    "human.cell_line.LQhCAGE",
    "human.timecourse.LQhCAGE",
]


def get_file_source(filename: str) -> str:
    """Determine if a file is from ENCODE or FANTOM5."""
    if filename.startswith("ENCFF") and filename.endswith(".bigWig"):
        return "encode"
    elif "CNhs" in filename or filename.endswith(".bw"):
        return "fantom5"
    else:
        return "unknown"


def download_file(filename: str, output_dir: Path, timeout: int = 300, connect_timeout: int = 30,
                  validate_only: bool = False) -> tuple[str, bool, str]:
    """Download a single bigwig file from ENCODE or FANTOM5."""
    global _shutdown_requested
    if _shutdown_requested:
        return filename, False, "shutdown requested"

    source = get_file_source(filename)

    if source == "encode":
        accession = filename.replace(".bigWig", "")
        output_path = output_dir / f"{accession}.bigWig"

        if validate_only:
            if output_path.exists() and _is_valid_bigwig(output_path):
                return filename, True, "valid"
            elif output_path.exists():
                return filename, False, f"invalid/partial ({output_path.stat().st_size} bytes)"
            else:
                return filename, False, "missing"

        url = f"{ENCODE_BASE_URL}/{accession}/@@download/{accession}.bigWig"
        return _download_url(url, output_path, filename, source, timeout, connect_timeout)

    elif source == "fantom5":
        output_path = output_dir / filename

        if validate_only:
            if output_path.exists() and _is_valid_bigwig(output_path):
                return filename, True, "valid"
            elif output_path.exists():
                return filename, False, f"invalid/partial ({output_path.stat().st_size} bytes)"
            else:
                return filename, False, "missing"

        if output_path.exists() and _is_valid_bigwig(output_path):
            return filename, True, "already exists"

        # Try each FANTOM5 subdirectory until we find the file
        from urllib.parse import quote
        encoded_filename = quote(filename)

        for subdir in FANTOM5_SUBDIRS:
            if _shutdown_requested:
                return filename, False, "shutdown requested"
            url = f"{FANTOM5_BASE_URL}/{subdir}/{encoded_filename}"
            success, msg = _try_download(url, output_path, timeout, connect_timeout)
            if success:
                return filename, True, f"downloaded (fantom5/{subdir})"

        return filename, False, "not found in any FANTOM5 subdirectory"
    else:
        return filename, False, f"unknown source for file: {filename}"


def _is_valid_bigwig(path: Path) -> bool:
    """Check if a file is a valid bigwig file."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        import pyBigWig
        bw = pyBigWig.open(str(path))
        # Try to access header to verify it's valid
        _ = bw.chroms()
        bw.close()
        return True
    except Exception:
        return False


def _try_download(url: str, output_path: Path, timeout: int = 300, connect_timeout: int = 30) -> tuple[bool, str]:
    """Try to download from a URL, return (success, message).

    Uses wget with resume capability (-c) and connection timeout.
    """
    # If file exists, check if it's already a valid bigwig
    if output_path.exists():
        if _is_valid_bigwig(output_path):
            return True, "already complete"
        # File exists but is incomplete/corrupted - try to resume or restart

    try:
        # Use wget with:
        # -c: continue/resume partial downloads
        # --connect-timeout: timeout for connection
        # --read-timeout: timeout for reads
        # -t 3: retry 3 times
        result = subprocess.run(
            [
                "wget", "-q", "-c",
                "--connect-timeout", str(connect_timeout),
                "--read-timeout", str(timeout),
                "-t", "3",
                "-O", str(output_path),
                url
            ],
            capture_output=True,
            text=True,
            timeout=timeout + connect_timeout + 60  # Allow extra time for retries
        )

        if result.returncode == 0 and _is_valid_bigwig(output_path):
            return True, "downloaded"
        else:
            # Download completed but file is invalid
            if output_path.exists():
                output_path.unlink()
            return False, result.stderr or "invalid bigwig file"

    except subprocess.TimeoutExpired:
        # Timeout - keep partial file for resume on next run
        if output_path.exists():
            size = output_path.stat().st_size
            if size > 0 and not _is_valid_bigwig(output_path):
                # Keep partial file for resume, but report failure
                return False, f"timeout (partial: {size} bytes, will resume)"
            elif size == 0:
                output_path.unlink()
        return False, "timeout"
    except Exception as e:
        if output_path.exists() and output_path.stat().st_size == 0:
            output_path.unlink()
        return False, str(e)


def _download_url(url: str, output_path: Path, filename: str, source: str,
                  timeout: int = 300, connect_timeout: int = 30) -> tuple[str, bool, str]:
    """Download a file from a single URL."""
    if output_path.exists() and _is_valid_bigwig(output_path):
        return filename, True, "already exists"

    success, msg = _try_download(url, output_path, timeout, connect_timeout)
    if success:
        return filename, True, f"downloaded ({source})"
    else:
        return filename, False, msg


def main():
    parser = argparse.ArgumentParser(description="Download ENCODE and FANTOM5 bigwig files")
    parser.add_argument("--bigwig_tsv", required=True,
                        help="Path to bigwig TSV file (e.g., data/bigwig/hg38.tsv)")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to save bigwig files")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel downloads")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Read timeout in seconds per file (default: 300)")
    parser.add_argument("--connect-timeout", type=int, default=30,
                        help="Connection timeout in seconds (default: 30)")
    parser.add_argument("--clean-partial", action="store_true",
                        help="Remove partial/corrupted files and re-download")
    parser.add_argument("--validate-only", action="store_true",
                        help="Only validate existing files, don't download")
    args = parser.parse_args()

    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read bigwig file list
    df = pd.read_csv(args.bigwig_tsv, sep='\t')

    # Extract unique filenames (keep full filename for FANTOM5 files)
    filenames = set()
    for col in ['fwd', 'rev']:
        if col in df.columns:
            for f in df[col]:
                filenames.add(f)

    filenames = sorted(filenames)

    # Count sources
    encode_count = sum(1 for f in filenames if get_file_source(f) == "encode")
    fantom5_count = sum(1 for f in filenames if get_file_source(f) == "fantom5")
    print(f"Found {len(filenames)} unique bigwig files to process:")
    print(f"  - ENCODE: {encode_count}")
    print(f"  - FANTOM5: {fantom5_count}")

    if args.validate_only:
        print("\nValidation mode: checking existing files only")
    else:
        print(f"\nTimeout settings: connect={args.connect_timeout}s, read={args.timeout}s")

    # Clean partial files if requested
    if args.clean_partial and not args.validate_only:
        print("\nCleaning partial/corrupted files...")
        cleaned = 0
        for filename in filenames:
            source = get_file_source(filename)
            if source == "encode":
                accession = filename.replace(".bigWig", "")
                output_path = output_dir / f"{accession}.bigWig"
            else:
                output_path = output_dir / filename

            if output_path.exists() and not _is_valid_bigwig(output_path):
                output_path.unlink()
                cleaned += 1
                print(f"  Removed: {filename}")
        print(f"Cleaned {cleaned} partial/corrupted files")

    # Download/validate in parallel
    successful = 0
    failed = 0
    failed_files = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_file, filename, output_dir,
                args.timeout, getattr(args, 'connect_timeout', 30),
                args.validate_only
            ): filename
            for filename in filenames
        }

        try:
            for i, future in enumerate(as_completed(futures), 1):
                if _shutdown_requested:
                    print("\nShutdown in progress, cancelling pending downloads...")
                    for f in futures:
                        f.cancel()
                    break

                filename, success, msg = future.result()
                # Truncate long filenames for display
                display_name = filename[:50] + "..." if len(filename) > 50 else filename
                if success:
                    successful += 1
                    print(f"[{i}/{len(filenames)}] {display_name}: {msg}")
                else:
                    failed += 1
                    failed_files.append((filename, msg))
                    print(f"[{i}/{len(filenames)}] {display_name}: FAILED - {msg}")
        except KeyboardInterrupt:
            print("\nInterrupted. Shutting down...")

    print(f"\nDone: {successful} successful, {failed} failed")

    # Write failed files list for easy re-run
    if failed_files:
        failed_log = output_dir / "failed_downloads.txt"
        with open(failed_log, 'w') as f:
            for filename, msg in failed_files:
                f.write(f"{filename}\t{msg}\n")
        print(f"Failed files logged to: {failed_log}")

    # Create updated TSV with full paths
    output_tsv = output_dir / "bigwig_paths.tsv"
    df_out = df.copy()
    for col in ['fwd', 'rev']:
        if col in df_out.columns:
            df_out[col] = df_out[col].apply(lambda x: str(output_dir / x))
    df_out.to_csv(output_tsv, sep='\t', index=False)
    print(f"Created path-updated TSV: {output_tsv}")


if __name__ == "__main__":
    main()
