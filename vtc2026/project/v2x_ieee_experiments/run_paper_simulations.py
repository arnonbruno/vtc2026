import argparse
import subprocess
import sys
from pathlib import Path
import time

# Define paths
PROJECT_ROOT = Path(__file__).parent.resolve()
EVAL_SCRIPT = PROJECT_ROOT / "evaluate_rhc.py"
RESULTS_DIR = PROJECT_ROOT / "results" / "paper_experiments"
PARENT_PROJECT_ROOT = PROJECT_ROOT.parent

def run_command(cmd, dry_run=False):
    print(f"\n[CMD] {' '.join(cmd)}")
    if not dry_run:
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as e:
            print(f"Error running command: {e}")
            pass

def experiment_1_offloading(dry_run=False, num_tracks=20, workers=4):
    print("\n" + "="*60)
    print("EXPERIMENT 1: The Trade-off of Edge Offloading (Local vs. MEC)")
    print("="*60)
    
    profiles = ["wired-lab", "nrv2x-20ms", "nrv2x-50ms", "lte-v2i-100ms"]
    offload_modes = ["local", "mec"]
    
    for profile in profiles:
        for offload in offload_modes:
            print(f"\n--- Running Profile: {profile}, Offload: {offload} ---")
            cmd = [
                sys.executable, str(EVAL_SCRIPT),
                "--config_path", str(PARENT_PROJECT_ROOT / "config" / "config.json"),
                "--model_path", str(PARENT_PROJECT_ROOT / "checkpoints" / "best_model_overall.pth"),
                "--net_profile", profile,
                "--offload", offload,
                "--num_tracks", str(num_tracks),
                "--workers", str(workers),
                "--shield" # Default to shield enabled for fair comparison unless testing resilience
            ]
            
            run_command(cmd, dry_run)
            
            # Rename result to keep it
            if not dry_run:
                src = PARENT_PROJECT_ROOT / "plots" / "evaluation_results_long.csv"
                if src.exists():
                    dst = RESULTS_DIR / f"exp1_profile_{profile}_offload_{offload}.csv"
                    src.rename(dst)
                    print(f"Saved results to {dst}")
                else:
                    print(f"Warning: Result file {src} not found!")

def experiment_2_comm_efficiency(dry_run=False, num_tracks=20, workers=4):
    print("\n" + "="*60)
    print("EXPERIMENT 2: Communication Efficiency and Preview Quality")
    print("="*60)
    
    # Fixed settings
    offload = "local"
    profile = "nrv2x-50ms" # Using a congested profile to make compression relevant
    
    eps_values = [0.0, 0.1, 0.2, 0.3]
    k_values = [60, 16, 8, 4]
    
    for eps in eps_values:
        for k in k_values:
            print(f"\n--- Running Eps: {eps}, Codec K: {k} ---")
            
            cmd = [
                sys.executable, str(EVAL_SCRIPT),
                "--config_path", str(PARENT_PROJECT_ROOT / "config" / "config.json"),
                "--model_path", str(PARENT_PROJECT_ROOT / "checkpoints" / "best_model_overall.pth"),
                "--net_profile", profile,
                "--offload", offload,
                "--preview_event_eps", str(eps),
                "--preview_codec_k", str(k),
                "--num_tracks", str(num_tracks),
                "--workers", str(workers),
                "--shield"
            ]
            
            run_command(cmd, dry_run)
            
            if not dry_run:
                src = PARENT_PROJECT_ROOT / "plots" / "evaluation_results_long.csv"
                if src.exists():
                    dst = RESULTS_DIR / f"exp2_eps_{eps}_k_{k}.csv"
                    src.rename(dst)
                    print(f"Saved results to {dst}")

def experiment_3_resilience(dry_run=False, num_tracks=20, workers=4):
    print("\n" + "="*60)
    print("EXPERIMENT 3: System Resilience and the Safety Shield")
    print("="*60)
    
    # Fixed settings
    offload = "mec"
    profile = "nrv2x-50ms" # High jitter/loss
    
    shield_settings = [True, False]
    
    for shield in shield_settings:
        print(f"\n--- Running Shield: {shield} ---")
        
        cmd = [
            sys.executable, str(EVAL_SCRIPT),
            "--config_path", str(PARENT_PROJECT_ROOT / "config" / "config.json"),
            "--model_path", str(PARENT_PROJECT_ROOT / "checkpoints" / "best_model_overall.pth"),
            "--net_profile", profile,
            "--offload", offload,
            "--num_tracks", str(num_tracks),
            "--workers", str(workers)
        ]
        
        if shield:
            cmd.append("--shield")
            
        run_command(cmd, dry_run)
        
        if not dry_run:
            src = PARENT_PROJECT_ROOT / "plots" / "evaluation_results_long.csv"
            if src.exists():
                dst = RESULTS_DIR / f"exp3_shield_{shield}.csv"
                src.rename(dst)
                print(f"Saved results to {dst}")
            else:
                print(f"Warning: Result file {src} not found!")

def main():
    parser = argparse.ArgumentParser(description="Run IEEE Access Paper Experiments")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3], help="Run specific experiment (default: all)")
    parser.add_argument("--num_tracks", type=int, default=20, help="Number of tracks per scenario")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    # Create results directory
    if not args.dry_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    if args.exp is None or args.exp == 1:
        experiment_1_offloading(args.dry_run, args.num_tracks, args.workers)
        
    if args.exp is None or args.exp == 2:
        experiment_2_comm_efficiency(args.dry_run, args.num_tracks, args.workers)
        
    if args.exp is None or args.exp == 3:
        experiment_3_resilience(args.dry_run, args.num_tracks, args.workers)

if __name__ == "__main__":
    main()

