# Edge–Cloud Vehicle Control under V2X Uncertainty

This research investigates collaborative vehicle control when communication
between a local controller and an edge service is delayed or interrupted. The
repository contains simulation, preview compression, local fallback and
hardware-in-the-loop (HIL) experiment scripts. It refers to a manuscript titled
“Resilient Edge-Cloud Collaborative Control under V2X Uncertainty”; its current
publication status has not been established in this repository.

```mermaid
flowchart LR
    A[Vehicle state and preview] --> B[Edge controller]
    B --> C[Network with delay or loss]
    C --> D[Local vehicle controller]
    D --> E[Control action and measurements]
    A --> D
```

## Directory Structure

```
vtc2026/project/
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
    cd vtc2026/project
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
    The network setup script hardcodes interface `eno1` and uses `sudo tc` to
    delete or change its traffic-control rules. Review and configure it for a
    dedicated, isolated test interface before any HIL run; it can interrupt
    network access. The scripts have not been validated on this checkout.

2.  **Run the Automated HIL Experiment:**
    ```bash
    python run_hil_experiment.py --profile wired --blackout
    ```
    *   The runner starts the server; the client must be configured and started separately.
    *   It introduces a 5-second blackout after 10 seconds.
    *   Results are saved to `hil_results.csv`.

## Analyzing Results

To process the raw CSV data and generate statistics:

```bash
python analyze_results.py
```

This will output statistical test results (t-tests, KS-tests) to the console.

## Note on Hardware-in-the-Loop (HIL)
The server binds to `0.0.0.0` and the client currently hardcodes
`192.168.50.1`; configure the actual addresses for the test network. The client
also imports `piml_rhc_controller.py`, which is not included in this checkout.
The runner does not launch the client or configure it for localhost.

## CPU smoke test and artifact limitations

From the repository root, the following test checks preview encoding and event
triggering without running a controller or changing network settings:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python -m unittest discover -s tests -v
```

The direct smoke-test dependencies are pinned; the full experiment requirements
are not. The repository does not contain a verified results table, a complete
HIL setup or established provenance linking the included checkpoint to a
specific paper version. Full simulations and HIL reproduction remain unverified.
Recorded or observed latency maxima should not be treated as formal WCET bounds.

Repository citation metadata is in [`CITATION.cff`](CITATION.cff). A
repository-wide license has not yet been established; contact the authors
before reuse.


