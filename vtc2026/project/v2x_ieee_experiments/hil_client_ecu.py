# hil_client_ecu.py (Version 2.2 - Pinned to a Single CPU Core)
import socket
import json
import numpy as np
import torch
import time
from pathlib import Path
import sys
import os
import psutil # Import the new library

# --- Tell Python where to find the 'controllers' module ---
PROJECT_DIR = Path(__file__).parent.resolve()
CONTROLLERS_DIR = PROJECT_DIR.parent / 'controllers'
sys.path.append(str(CONTROLLERS_DIR))
sys.path.append(str(PROJECT_DIR.parent)) # Add project root for utils and models

# --- Debug Checks ---
print(f"Debug: Project Root: {PROJECT_DIR.parent}")
models_path = PROJECT_DIR.parent / "models.py"
if not models_path.exists():
    print(f"❌ CRITICAL ERROR: 'models.py' NOT found at {models_path}")
    print("Please ensure you have copied 'models.py' to the 'Thesis/Python/project' directory on the Raspberry Pi.")
    sys.exit(1)
else:
    print(f"✅ Found models.py at {models_path}")

# --- Import your project-specific class now that the path is set ---
from piml_rhc_controller import PIML_RHC_Controller

# --- Configuration ---
HOST_PC_IP = '192.168.50.1'
PORT = 65432
CONFIG_DIR = PROJECT_DIR.parent / 'config'

# (The send_message and receive_message functions remain unchanged)
def receive_message(sock):
    """Receives a message with a 4-byte length prefix."""
    try:
        msg_len_bytes = sock.recv(4)
        if not msg_len_bytes: return None
        msg_len = int.from_bytes(msg_len_bytes, 'big')
        chunks, bytes_recd = [], 0
        while bytes_recd < msg_len:
            chunk = sock.recv(min(msg_len - bytes_recd, 4096))
            if not chunk: raise RuntimeError("Socket connection broken")
            chunks.append(chunk)
            bytes_recd += len(chunk)
        return b''.join(chunks).decode('utf-8')
    except Exception as e:
        print(f"Error receiving message: {e}")
        return None

def send_message(sock, message_dict):
    """Sends a message with a 4-byte length prefix."""
    try:
        payload = json.dumps(message_dict).encode('utf-8')
        msg_len = len(payload)
        sock.sendall(msg_len.to_bytes(4, 'big'))
        sock.sendall(payload)
    except Exception as e:
        print(f"Error sending message: {e}")


def main():
    # --- PIN PROCESS TO A SINGLE CPU CORE ---
    try:
        core_to_pin = 0 # Use the first CPU core
        p = psutil.Process(os.getpid())
        p.cpu_affinity([core_to_pin])
        print(f"✅ Process successfully pinned to CPU Core {core_to_pin}.")
    except Exception as e:
        print(f"⚠️  Warning: Could not pin process to CPU core. {e}")
    
    print("🍓 PIML-RHC ECU Client Initializing...")

    # --- Load Configuration and Model Assets from subfolders ---
    try:
        with open(CONFIG_DIR / 'config.json', 'r') as f:
            config = json.load(f)

        feature_mins = torch.load(CONFIG_DIR / 'feature_mins.pt').numpy()
        feature_maxs = torch.load(CONFIG_DIR / 'feature_maxs.pt').numpy()
        
        # --- Use a relative path or a robust lookup for the model ---
        # This path was hardcoded to the workstation path, which won't work on the RPi
        # We will look for the model in the same 'plots' structure relative to the project root
        model_rel_path = "final_model_research_20250929_141948.pth"
        model_path = PROJECT_DIR.parent / model_rel_path
        
        # If that fails, try a simpler location (e.g., if you copied it to the root)
        if not model_path.exists():
            print(f"⚠️ Model not found at {model_path}. Checking project root...")
            model_path = PROJECT_DIR.parent / "final_model_research_20250929_141948.pth"
        
        if not model_path.exists():
             raise FileNotFoundError(f"Could not find model file! Searched in: {model_path}")

        device = torch.device('cpu')

        controller = PIML_RHC_Controller(
            model_path=str(model_path), # Convert Path to string
            config=config,
            feature_mins=feature_mins,
            feature_maxs=feature_maxs,
            device=device
        )
        print("✅ Controller and assets loaded successfully.")
    except Exception as e:
        print(f"❌ ERROR: Could not load model or config files. Check paths. {e}")
        return

    # --- Connect to Server ---
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((HOST_PC_IP, PORT))
                print(f"✅ Connected to World Simulator at {HOST_PC_IP}:{PORT}")

                # --- Main Inference Loop ---
                while True:
                    json_data = receive_message(s)
                    if json_data is None:
                        print("Connection closed by server.")
                        break
                    
                    state_data = json.loads(json_data)
                    history = np.array(state_data['history_window'])
                    future = np.array(state_data['future_references'])

                    torque, gear, brake = controller.get_action(history, future)

                    action_packet = {
                        "torque_action": torque,
                        "gear_action": gear,
                        "brake_action": brake
                    }
                    send_message(s, action_packet)

        except ConnectionRefusedError:
            print(f"Connection to {HOST_PC_IP} refused. Is the server running? Retrying in 5 seconds...")
            time.sleep(5)
        except socket.gaierror as e:
             print(f"Network error: {e}. Check HOST_PC_IP. Retrying in 5 seconds...")
             time.sleep(5)
        except Exception as e:
            print(f"An error occurred: {e}. Reconnecting...")
            time.sleep(5)


if __name__ == "__main__":
    main()