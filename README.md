# IEEE Access Experiments - Replication Package

This package contains the source code and configuration files required to replicate the experiments presented in the paper "Resilient Edge-Cloud Collaborative Control under V2X Uncertainty".

## Directory Structure

```
project/
├── config/                 # Simulation configuration and normalization parameters
├── v2x_ieee_experiments/   # Main experiment scripts
├── models.py               # PIML Model definition
├── utils.py                # Utility functions
├── requirements.txt        # Python dependencies
└── final_model_....pth     # Pre-trained PIML model checkpoint
```

## Prerequisites

1.  **Python 3.8+**
2.  **Linux Environment** (Recommended for network emulation, specifically `tc-netem`)
3.  **Dependencies:** Install via pip:
    ```bash
    pip install -r requirements.txt
    ```
4.  **System Tools:**
    *   `iproute-tc` (required for HIL network emulation on Linux):
        ```bash
        sudo dnf install iproute-tc  # Fedora/RHEL
        # OR
        sudo apt-get install iproute2 # Ubuntu/Debian
        ```

## Running the Experiments

Navigate to the experiment directory:
```bash
cd v2x_ieee_experiments
```

### Experiment 1: Offloading Viability & Experiment 2: Efficiency
These simulations are automated by `run_paper_simulations.py`.

1.  **Run the Simulations:**
    ```bash
    python run_paper_simulations.py
    ```
    *   This will execute the simulations for varying latencies (Exp 1) and compression levels (Exp 2).
    *   Results will be saved as CSV files in the `results/` subdirectory.

### Experiment 3: HIL Blackout Validation
This requires a setup with a "Server" (Simulator) and a "Client" (ECU/Controller). For replication on a single machine (using localhost), follow these steps:

1.  **Prepare Network Emulation (Linux Only):**
    The script `run_hil_experiment.py` attempts to use `sudo tc` to emulate network faults. Ensure you have sudo privileges or disable the network setup in the script if testing logic only.

2.  **Run the Automated HIL Experiment:**
    ```bash
    sudo python run_hil_experiment.py
    ```
    *   This script launches `hil_server_simulator.py` and `hil_client_ecu.py` automatically.
    *   It introduces a 5-second blackout after 10 seconds.
    *   Results are saved to `hil_results.csv`.

## Analyzing Results

To process the raw CSV data and generate statistics:

```bash
python analyze_results.py
```

This will output statistical test results (t-tests, KS-tests) to the console.

## Note on Hardware-in-the-Loop (HIL)
The provided scripts are configured for a specific IP setup (Server: 192.168.1.183, Client: 192.168.1.100) as described in the paper. For single-machine replication, `run_hil_experiment.py` handles the orchestration over `localhost` (or `0.0.0.0`) automatically. If deploying to actual hardware (RPi + Workstation), edit `hil_client_ecu.py` and `hil_server_simulator.py` to match your IP addresses.


