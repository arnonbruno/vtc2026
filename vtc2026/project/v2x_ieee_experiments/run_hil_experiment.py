import argparse
import subprocess
import time
import sys
import signal
import os
from pathlib import Path

# No changes needed actually as PROJECT_ROOT points to the folder containing the scripts
PROJECT_ROOT = Path(__file__).parent.resolve()
HIL_SERVER_SCRIPT = PROJECT_ROOT / "hil_server_simulator.py"
NET_SETUP_SCRIPT = PROJECT_ROOT / "setup_hil_network.sh"

def setup_network(profile):
    print(f"[HIL-Runner] Setting up network profile: {profile}")
    subprocess.check_call(["sudo", "bash", str(NET_SETUP_SCRIPT), profile])

def start_blackout():
    print("[HIL-Runner] ⚠️  INITIATING NETWORK BLACKOUT ⚠️")
    subprocess.check_call(["sudo", "bash", str(NET_SETUP_SCRIPT), "blackout"])

def run_experiment(profile, do_blackout=False):
    # 1. Setup Network
    setup_network(profile)
    
    # 2. Start HIL Server
    print(f"[HIL-Runner] Starting HIL Server Simulator using: {sys.executable}")
    server_process = subprocess.Popen(
        [sys.executable, str(HIL_SERVER_SCRIPT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    blackout_triggered = False
    client_connected = False
    start_time = time.time()
    
    try:
        # Read output line by line to detect connection and manage blackout timing
        while True:
            output = server_process.stdout.readline()
            if output == '' and server_process.poll() is not None:
                break
            if output:
                print(f"[Server] {output.strip()}")
                
                # Check for connection
                if "Connected by" in output:
                    print("[HIL-Runner] Client connected! Simulation starting.")
                    client_connected = True
                    start_time = time.time() # Reset timer on connection
                
                # Trigger blackout logic (Only if client is connected)
                if do_blackout and client_connected and not blackout_triggered:
                    # Wait 10 seconds into the simulation
                    if time.time() - start_time > 10: 
                        start_blackout()
                        blackout_triggered = True
                        
                        # Schedule restoration
                        time.sleep(5)
                        print("[HIL-Runner] Restoring network...")
                        setup_network(profile)
        
        # Check for errors after process finishes
        _, stderr_output = server_process.communicate()
        if server_process.returncode != 0:
             print(f"\n[HIL-Runner] ❌ Server exited with error (Code {server_process.returncode}):")
             print(stderr_output)

    except KeyboardInterrupt:
        print("\n[HIL-Runner] Interrupted by user.")
    finally:
        print("[HIL-Runner] Cleaning up...")
        server_process.terminate()
        # Reset network to wired/clean state
        setup_network("reset")

def main():
    parser = argparse.ArgumentParser(description="Run HIL Experiment with Network Emulation")
    parser.add_argument("--profile", type=str, default="wired", 
                        choices=["wired", "nrv2x-20", "nrv2x-50", "lte"],
                        help="Network profile to emulate")
    parser.add_argument("--blackout", action="store_true", help="Trigger a 5s blackout during the run")
    
    args = parser.parse_args()
    
    run_experiment(args.profile, args.blackout)

if __name__ == "__main__":
    main()

