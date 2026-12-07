"""Run steps 1-5 in order with the same options.

    python run_all.py              # real Adult data (data/ folder or OpenML download)
    python run_all.py --quick      # fewer seeds and smaller sweeps
    python run_all.py --synthetic  # fake data, only to test that everything runs
"""
import subprocess
import sys
import time

STEPS = ["step1_explore_data", "step2_baseline_models", "step3_fairness_audit",
         "step4_fairness_mitigation", "step5_slt_analysis"]

if __name__ == "__main__":
    t0 = time.time()
    for s in STEPS:
        print(f"\n=== {s} ===")
        subprocess.run([sys.executable, f"steps/{s}.py", *sys.argv[1:]], check=True)
    print(f"\nAll steps finished in {time.time() - t0:.0f}s. See results/ and figures/.")
