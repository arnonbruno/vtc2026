# hil_server_simulator.py (Version 2.2 - Loop Bounds Corrected)
import socket
import json
import numpy as np
import torch
import time
import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm

PROJECT_DIR = Path(__file__).parent.resolve()
CONFIG_DIR = PROJECT_DIR.parent / 'config'
sys.path.append(str(PROJECT_DIR.parent))

from utils import (
    generate_sequences_consistent,
    simulate_one_step_soft,
    calc_energy_efficiency_torch
)

# --- Configuration ---
HOST = '0.0.0.0'  # Listen on all interfaces
PORT = 65432

def send_message(sock, message_dict):
    """Sends a message with a 4-byte length prefix."""
    payload = json.dumps(message_dict).encode('utf-8')
    msg_len = len(payload)
    sock.sendall(msg_len.to_bytes(4, 'big'))
    sock.sendall(payload)

def receive_message(sock):
    """Receives a message with a 4-byte length prefix."""
    msg_len_bytes = sock.recv(4)
    if not msg_len_bytes:
        return None
    msg_len = int.from_bytes(msg_len_bytes, 'big')
    
    data = sock.recv(msg_len)
    return data.decode('utf-8')

def main():
    print("🖥️  PIML-RHC World Simulator Initializing...")

    # --- Load Configuration and Assets ---
    try:
        with open(CONFIG_DIR / 'config.json', 'r') as f:
            config = json.load(f)
        
        phys_params = config["vehicle_physical_params"]
        gear_ratios = torch.tensor(phys_params["gear_ratios"], dtype=torch.float32)
        gear_neg_limits = torch.tensor(phys_params["gear_neg_limits"], dtype=torch.float32)
        max_pos_tq = phys_params["max_pos_tq"]

        feature_mins = torch.load(CONFIG_DIR / 'feature_mins.pt').numpy()
        feature_maxs = torch.load(CONFIG_DIR / 'feature_maxs.pt').numpy()
        print("✅ Config and physics parameters loaded.")
    except Exception as e:
        print(f"❌ ERROR: Could not load config files. Check paths. {e}")
        return
        
    # --- Generate a challenging "Stop-and-Go Hills" scenario ---
    print("Generating HIL test scenario...")
    sgh_config = config.copy()
    sgh_config["data_generation_params"]["track_length"] = 300
    sgh_config["data_generation_params"]["stop_go_prob"] = 1.0
    sgh_config["data_generation_params"]["max_slope_deg"] = 4.0
    sgh_config["mass_range_training"] = [65000, 70000]

    slopes, ref_speeds, vparams_list, start_speeds, _ = generate_sequences_consistent(
        n_samples=1, track_length=sgh_config["data_generation_params"]["track_length"], config_data=sgh_config
    )
    
    vparams = vparams_list[0]
    track_slopes = slopes[0]
    track_ref_speeds = ref_speeds[0]
    initial_speed = start_speeds[0]
    
    print(f"✅ Scenario generated: 300 steps, mass={vparams['mass']:.0f}kg.")

    # --- Initialize Simulation State ---
    current_speed = torch.tensor([initial_speed], dtype=torch.float32)
    history_states = np.zeros((config["past_context_steps"], config["num_model_features"]))
    history_states[:, 1:7] = [vparams[k] for k in ['wheel_radius', 'mass', 'rho', 'Cd', 'A', 'Crr']]
    history_states[:, 7] = initial_speed
    history_states[:, 8] = track_ref_speeds.mean()

    results_log = []

    # --- HIL Communication Setup ---
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, PORT))
        s.listen()
        print(f"Listening on {HOST}:{PORT}. Waiting for ECU (Raspberry Pi) to connect...")
        conn, addr = s.accept()
        with conn:
            print(f"✅ Connected by {addr}. Starting HIL simulation...")

            # --- Main HIL Simulation Loop ---
            # CORRECTED calculation for the number of steps
            num_steps = len(track_slopes) - config["future_horizon_steps"] - config["past_context_steps"]

            for step in tqdm(range(num_steps)):
                # Print heartbeat every 10 steps so the supervisor script can wake up and check timers
                if step % 10 == 0:
                    print(f"Step {step}/{num_steps}", flush=True)

                # 1. Construct the full input window for the model
                history_states = np.roll(history_states, -1, axis=0)
                current_time_idx = step + config["past_context_steps"] - 1
                history_states[-1, 0] = track_slopes[current_time_idx]
                history_states[-1, 7] = current_speed.item()
                
                future_references = np.zeros((config["future_horizon_steps"], config["num_model_features"]))
                future_start = current_time_idx + 1
                future_end = future_start + config["future_horizon_steps"]
                future_references[:, 0] = track_slopes[future_start:future_end]
                future_references[:, 1:7] = history_states[0, 1:7]
                future_references[:, 7] = track_ref_speeds[future_start:future_end]
                future_references[:, 8] = track_ref_speeds.mean()
                
                # 2. Send state to RPi and measure latency
                state_packet = {"history_window": history_states.tolist(), "future_references": future_references.tolist()}
                t_start = time.perf_counter()
                send_message(conn, state_packet)
                action_json = receive_message(conn)
                t_end = time.perf_counter()
                
                if action_json is None: break
                action = json.loads(action_json)

                # 3. Apply received action in the physics simulator
                torque_cmd = torch.tensor([[action["torque_action"]]])
                brake_cmd = torch.tensor([[action["brake_action"]]])
                gear_probs = torch.zeros(1, config["num_gears"])
                gear_probs[0, action["gear_action"]] = 1.0

                vp_tensor = torch.tensor(list(vparams.values()))
                slope_rad = torch.tensor([track_slopes[current_time_idx + 1]])
                
                ext_slope_force = vp_tensor[1] * 9.81 * torch.sin(slope_rad)
                ext_air_drag = 0.5 * vp_tensor[2] * vp_tensor[3] * vp_tensor[4] * (current_speed**2)
                ext_rolling_res = vp_tensor[1] * 9.81 * vp_tensor[5] * torch.cos(slope_rad)

                next_speed, energy, _, _, _, _, rpm, torque_applied = simulate_one_step_soft(
                    engine_torque=torque_cmd, brake_signal=brake_cmd, gear_probs=gear_probs,
                    gear_ratios=gear_ratios, gear_neg_limits=gear_neg_limits, max_pos_tq=max_pos_tq,
                    current_speed=current_speed, wheel_radius=vp_tensor[0], vehicle_mass=vp_tensor[1],
                    ext_slope_force=ext_slope_force, ext_air_drag=ext_air_drag, ext_rolling_res=ext_rolling_res,
                    engine_efficiency_func=calc_energy_efficiency_torch, device=torch.device('cpu'), config=config
                )
                current_speed = next_speed

                # 4. Log results
                results_log.append({
                    "step": step, "loop_latency_ms": (t_end - t_start) * 1000,
                    "sim_speed_mps": current_speed.item(), "ref_speed_mps": track_ref_speeds[current_time_idx + 1],
                    "slope_deg": np.rad2deg(track_slopes[current_time_idx + 1]),
                    "torque_cmd": action["torque_action"], "gear_cmd": action["gear_action"], "brake_cmd": action["brake_action"],
                    "sim_rpm": rpm.item(), "torque_applied_nm": torque_applied.item(), "energy_kwh": energy.item()
                })

    # --- Save Results ---
    results_df = pd.DataFrame(results_log)
    results_path = PROJECT_DIR / "hil_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n✅ HIL Simulation finished. Results saved to {results_path}")

if __name__ == "__main__":
    main()