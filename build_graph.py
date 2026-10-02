import argparse
import time
from creater import DataCreator
from creater import HarvardGraphCreator

parser = argparse.ArgumentParser(description="Graph processing script")
parser.add_argument("--data_type", type=str, required=True, help="Dataset name (e.g., kaggle, harvard)")
parser.add_argument("--mode", type=str, choices=["fstogen", "faster"], required=True, help="Build FSTO-Gen or FASTER graph")
parser.add_argument("--run_id", type=int, default=None, help="Run ID")
args = parser.parse_args()

data_type = args.data_type
use_faster = args.mode == "faster"
run_id = args.run_id
if 'harvard' not in data_type:
    print(f"Building {'FASTER' if use_faster else 'FSTO-Gen'} Graph for {data_type}")
    start_time = time.time()
    creator = DataCreator(data_type, use_faster=use_faster, run_id=run_id)
    g = creator.build_graph(sleep_time=0, use_presaved=False)
    end_time = time.time()
else:
    print(f"Building {'FASTER' if use_faster else 'FSTO-Gen'} Graph for {data_type}")
    start_time = time.time()
    creator = HarvardGraphCreator(data_type=data_type, use_faster=use_faster, run_id=run_id)
    g = creator.build_graph(sleep_time=0, use_presaved=False)
    end_time = time.time()

print(f"{'FASTER' if use_faster else 'FSTO-Gen'} Time taken: {(end_time - start_time) / 60:.2f} minutes")
