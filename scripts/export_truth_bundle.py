"""Writes the VOCALS-REx truth bundle from the flight netCDFs, so that machines without them can run the workers
(``VOCALS_DATA=<bundle.npz>``; `vocals_io.load_all_profiles` reads either).

Usage: export_truth_bundle.py <netcdf_dir> <out.npz>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from JAXDISORT import vocals_io as vio         # noqa: E402

if __name__ == "__main__":
    profiles = vio.load_all_profiles(sys.argv[1])
    vio.save_profiles(profiles, sys.argv[2])
    print(f"{len(profiles)} profiles -> {sys.argv[2]}")
