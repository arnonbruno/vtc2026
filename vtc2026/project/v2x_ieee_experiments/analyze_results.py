import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, ks_2samp
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

# Configuration
RESULTS_DIR = Path(__file__).parent / "results" / "paper_experiments"
OUTPUT_DIR = Path(__file__).parent / "analysis_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Experiment 1: Architectural Justification ---
def analyze_experiment_1():
    print("\n--- Analyzing Experiment 1: Offloading Trade-off ---")
    
    profiles = ["wired-lab", "nrv2x-20ms", "nrv2x-50ms", "lte-v2i-100ms"]
    latencies = {
        "wired-lab": 0.1,
        "nrv2x-20ms": 20.0,
        "nrv2x-50ms": 50.0,
        "lte-v2i-100ms": 100.0
    }
    
    data = []
    
    for profile in profiles:
        for offload in ["local", "mec"]:
            fpath = RESULTS_DIR / f"exp1_profile_{profile}_offload_{offload}.csv"
            if fpath.exists():
                df = pd.read_csv(fpath)
                # Calculate metrics
                mean_rmse = df["RMSE vs ServedTarget (m/s)"].mean()
                total_energy = df["Total Energy (kWh)"].mean()
                deadline_miss = df["Deadline Miss Rate (%)"].mean()
                effective_time_mean = df["Effective Time (ms)"].mean() if "Effective Time (ms)" in df.columns else 0
                effective_time_std = df["Effective Time (ms)"].std() if "Effective Time (ms)" in df.columns else 0
                
                data.append({
                    "Profile": profile,
                    "Latency": latencies[profile],
                    "Offload": offload,
                    "RMSE": mean_rmse,
                    "Energy": total_energy,
                    "DeadlineMiss": deadline_miss,
                    "EffectiveTimeMean": effective_time_mean,
                    "EffectiveTimeStd": effective_time_std,
                    "RawDF": df
                })
    
    results_df = pd.DataFrame(data)
    print(results_df[["Profile", "Offload", "RMSE", "Energy", "DeadlineMiss"]])
    
    # 1. Crossover Point (Golden Plot 1 Data)
    plt.figure(figsize=(10, 6))
    local_data = results_df[results_df["Offload"] == "local"].sort_values("Latency")
    mec_data = results_df[results_df["Offload"] == "mec"].sort_values("Latency")
    
    plt.plot(local_data["Latency"], local_data["RMSE"], marker='o', label='Local (ECU)')
    plt.plot(mec_data["Latency"], mec_data["RMSE"], marker='x', label='MEC (Offload)')
    plt.xlabel('Network Latency (ms)')
    plt.ylabel('RMSE Tracking Error (m/s)')
    plt.title('Fig 1: Local vs. MEC Control Error Crossover')
    plt.legend()
    plt.grid(True)
    plt.savefig(OUTPUT_DIR / "fig1_crossover.png")
    
    # Find intersection
    # Simple linear interpolation
    # Local is roughly constant (independent of network), MEC increases with latency
    local_rmse_mean = local_data["RMSE"].mean()
    # Find where MEC crosses Local
    # mec_rmse(lat) = m * lat + c
    # This is approximate
    
    # 2. Statistical Test (Welch's t-test at 20ms)
    mec_20 = pd.read_csv(RESULTS_DIR / "exp1_profile_nrv2x-20ms_offload_mec.csv")
    local_20 = pd.read_csv(RESULTS_DIR / "exp1_profile_nrv2x-20ms_offload_local.csv")
    
    stat, p_val = ttest_ind(mec_20["RMSE vs ServedTarget (m/s)"], local_20["RMSE vs ServedTarget (m/s)"], equal_var=False)
    print(f"\n[Exp 1] Welch's t-test (MEC vs Local @ 20ms): statistic={stat:.4f}, p-value={p_val:.4e}")
    
    # 3. Energy Trade-off (Ideal 5G: nrv2x-20ms)
    # MEC Energy = Vehicle Energy (Fuel) + Transmission Energy? 
    # Simulation "Total Energy" usually implies Engine Fuel. 
    # Check if Compute Energy is significant.
    # Usually, ECU compute is negligible compared to propulsion, but let's check if metric exists.
    # "Compute Energy (kJ)" is in the columns.
    
    mec_energy_mean = mec_20["Total Energy (kWh)"].mean()
    local_energy_mean = local_20["Total Energy (kWh)"].mean()
    print(f"[Exp 1] Energy @ 20ms: MEC={mec_energy_mean:.4f} kWh, Local={local_energy_mean:.4f} kWh")
    
    # 4. Jitter Analysis
    # Compare EffectiveTimeStd vs DeadlineMiss
    print("\n[Exp 1] Jitter Analysis:")
    print(results_df[["Profile", "Offload", "EffectiveTimeMean", "EffectiveTimeStd", "DeadlineMiss"]])

    return results_df

# --- Experiment 2: Efficiency ---
def analyze_experiment_2():
    print("\n--- Analyzing Experiment 2: Efficiency & Scalability ---")
    
    eps_values = [0.0, 0.1, 0.2, 0.3]
    k_values = [60, 16, 8, 4]
    
    data = []
    
    baseline_df = pd.read_csv(RESULTS_DIR / "exp2_eps_0.0_k_60.csv") # Uncompressed baseline
    
    for eps in eps_values:
        for k in k_values:
            fpath = RESULTS_DIR / f"exp2_eps_{eps}_k_{k}.csv"
            if fpath.exists():
                df = pd.read_csv(fpath)
                
                bandwidth = df["Bytes/Step Preview"].mean()
                update_rate = df["Preview Update Rate (Hz)"].mean()
                
                rmse = df["RMSE vs ServedTarget (m/s)"].mean()
                data.append({
                    "Eps": eps,
                    "K": k,
                    "Bandwidth": bandwidth,
                    "RMSE": rmse,
                    "RawDF": df
                })
                
    results_df = pd.DataFrame(data)
    
    # 1. Pareto Frontier (Golden Plot 2)
    plt.figure(figsize=(10, 6))
    plt.scatter(results_df["Bandwidth"], results_df["RMSE"], c=results_df["Eps"], cmap='viridis', s=100)
    plt.colorbar(label='Epsilon (Event Trigger)')
    
    # Highlight specific points (Pareto)
    # Sort by bandwidth, find minimum RMSE so far
    sorted_df = results_df.sort_values("Bandwidth")
    pareto_points = []
    min_rmse = float('inf')
    
    for _, row in sorted_df.iterrows():
        if row["RMSE"] < min_rmse:
            pareto_points.append(row)
            min_rmse = row["RMSE"]
            
    pareto_df = pd.DataFrame(pareto_points)
    plt.plot(pareto_df["Bandwidth"], pareto_df["RMSE"], 'r--', label='Pareto Frontier')
    
    plt.xlabel('Bandwidth Usage (Bytes/step)')
    plt.ylabel('Control Error (RMSE m/s)')
    plt.title('Fig 2: Bandwidth vs. Performance Pareto Front')
    plt.grid(True)
    plt.legend()
    plt.savefig(OUTPUT_DIR / "fig2_pareto.png")
    
    # 2. Knee Point
    # Visually from plot or calculate derivative
    
    # 3. Statistical Test (KS Test: DCT-16 vs Baseline)

    dct16_df = pd.read_csv(RESULTS_DIR / "exp2_eps_0.0_k_16.csv")
    
    # Note: These CSVs are per-track summaries (1 row per track). 

    
    stat, p_val = ks_2samp(baseline_df["RMSE vs ServedTarget (m/s)"], dct16_df["RMSE vs ServedTarget (m/s)"])
    print(f"\n[Exp 2] KS Test (DCT-16 vs Baseline RMSE dist): statistic={stat:.4f}, p-value={p_val:.4e}")
    
    return results_df

# --- Experiment 3: Resilience ---
def analyze_experiment_3():
    print("\n--- Analyzing Experiment 3: Resilience ---")
    
    # We expect Exp 3 files to be available if the user ran them.
    # Filenames: exp3_shield_True.csv, exp3_shield_False.csv
    
    shield_true_path = RESULTS_DIR / "exp3_shield_True.csv"
    shield_false_path = RESULTS_DIR / "exp3_shield_False.csv"
    
    if not shield_true_path.exists() or not shield_false_path.exists():
        print("[WARNING] Experiment 3 results not found. Skipping Exp 3 analysis.")
        return
        
    df_true = pd.read_csv(shield_true_path)
    df_false = pd.read_csv(shield_false_path)
    
    # Metrics

    
    rmse_true = df_true["RMSE vs Setpoint (m/s)"].mean()
    rmse_false = df_false["RMSE vs Setpoint (m/s)"].mean()
    
    print(f"[Exp 3] RMSE Shield=True: {rmse_true:.4f}")
    print(f"[Exp 3] RMSE Shield=False: {rmse_false:.4f}")
    
    # Statistical Test: Compare RMSEs? 
    stat, p_val = ttest_ind(df_true["RMSE vs Setpoint (m/s)"], df_false["RMSE vs Setpoint (m/s)"], equal_var=False)
    print(f"[Exp 3] t-test (Shield vs No-Shield RMSE): p={p_val:.4e}")
    
    # Fig 3: Time-Series Stack


def main():
    print("Starting Analysis...")
    analyze_experiment_1()
    analyze_experiment_2()
    analyze_experiment_3()
    print("\nAnalysis Complete. Plots saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()

