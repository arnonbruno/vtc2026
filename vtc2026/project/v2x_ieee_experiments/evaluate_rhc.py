# -*- coding: utf-8 -*-
"""
Robust, fair evaluation for PIML‑RHC vs. classic baselines, MPC (heuristic & acados), DP, and Memo-LUT.

- Everyone is rolled forward by the same differentiable step: simulate_one_step_soft (utils.py).
- Classic controllers consume a scalar next-step target; MPC & PIML consume a horizon preview.
- CPU-only fairness: we force CPU for all controllers & physics.
- acados is optional:
  * If present & working, "MPC-acados" appears in results.
  * If import/build fails, it's skipped gracefully (and destructor noise is suppressed).
- Multiprocessing: we use 'spawn' when acados is present (safer with native libs), else 'forkserver'.

Usage:
  python evaluate_rhc.py \
    --model_path checkpoints/best_model_overall.pth \
    --config_path config/config.json \
    --num_tracks 10 --track_len 60 --workers 24
"""
import os, sys, json, argparse, time, copy, warnings
from pathlib import Path

# --- keep CPU fairness and avoid oversubscription ---
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# Network simulation imports (COMSNETS additions)
# --------------------------------------------------------------------------------------
try:
    from net_profiles import PROFILES, get_profile
    from preview_codec import encode_preview, decode_preview, event_trigger_threshold
except ImportError:
    print("[WARNING] Network modules not found. Running in standalone mode.")
    PROFILES = None

# --------------------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONTROLLERS_DIR = PROJECT_ROOT / "controllers"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if CONTROLLERS_DIR.exists() and str(CONTROLLERS_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROLLERS_DIR))

# --------------------------------------------------------------------------------------
# Project modules
# --------------------------------------------------------------------------------------
from models import HorizonTransformer  # ensure class import works for PIML init
from utils import (  # functions called by this evaluator
    set_seeds,
    generate_sequences_consistent,
    simulate_one_step_ref_controller,
    simulate_one_step_soft,
    calc_energy_efficiency_torch,
)  # :contentReference[oaicite:0]{index=0}

from controllers.p_controller import P_Controller
from controllers.pid_controller import PID_Controller
from controllers.mpc_controller import MPC_Controller_HeuristicGear
from controllers.piml_rhc_controller import PIML_RHC_Controller
from controllers.dp_controller import DP_Controller

# Optional memo baseline
def _load_memoization_controller_class():
    try:
        from memoization_controller import MemoizationController  # repo root
        return MemoizationController
    except Exception:
        try:
            from controllers.memoization_controller import MemoizationController
            return MemoizationController
        except Exception:
            return None
MemoizationController = _load_memoization_controller_class()

# ======================================================================================
# acados setup helpers (optional)
# ======================================================================================
_HAS_ACADOS = False
_ACADOS_IMPORT_ERR = None

def _ensure_acados_env_from_config(cfg: dict):
    """Try to configure the environment from your repo layout & config paths."""
    paths = cfg.get("paths", {})
    base = Path(paths.get("base_project_dir", PROJECT_ROOT)).resolve()
    acados_dir = base / "acados"
    if acados_dir.is_dir():
        os.environ.setdefault("ACADOS_SOURCE_DIR", str(acados_dir))
        lib_dir = acados_dir / "lib"
        if lib_dir.is_dir():
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            if str(lib_dir) not in cur.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur}" if cur else str(lib_dir)
        # Ensure python interface is importable even if editable install wasn't used
        py_dir = acados_dir / "interfaces" / "acados_template"
        if py_dir.is_dir() and str(py_dir) not in sys.path:
            sys.path.insert(0, str(py_dir))

def _try_import_acados_quietly():
    """
    Best-effort import of acados_template, with a destructor monkey-patch to silence
    the 'solver_created' AttributeError if __init__ fails inside worker processes.
    """
    global _HAS_ACADOS, _ACADOS_IMPORT_ERR
    try:
        from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel  # noqa: F401
        # Monkey-patch: make __del__ a no-op to avoid GC-time AttributeError noise.
        try:
            AcadosOcpSolver.__del__ = lambda self: None  # no-op destructor
        except Exception:
            pass
        _HAS_ACADOS = True
    except Exception as e:
        _HAS_ACADOS = False
        _ACADOS_IMPORT_ERR = e

# ======================================================================================
# Small helpers (targets, gearing)
# ======================================================================================
def choose_plausible_start_gear(initial_speed_mps: float, vparams: dict, phys_params: dict,
                                rpm_min: float, rpm_max: float) -> int:
    """Pick a feasible initial gear based on initial speed and RPM bounds."""
    wheel_radius = float(vparams["wheel_radius"])
    final_drive_ratio = float(phys_params.get("final_drive_ratio", 3.42))
    gear_ratios = np.array(phys_params["gear_ratios"], dtype=np.float32)
    if initial_speed_mps < 1e-3:
        return int(0)
    wheel_omega = initial_speed_mps / max(wheel_radius, 1e-6)
    engine_omega_all = wheel_omega * gear_ratios * final_drive_ratio
    rpms = engine_omega_all * (60.0 / (2 * np.pi))
    valid_mask = (rpms >= rpm_min) & (rpms <= rpm_max)
    if valid_mask.any():
        target = 0.5 * (rpm_min + rpm_max)
        idx = int(np.argmin(np.abs(rpms[valid_mask] - target)))
        return int(np.where(valid_mask)[0][idx])
    return int(np.argmin(np.abs(rpms - 0.5 * (rpm_min + rpm_max))))

def build_future_slopes(slopes, t, horizon):
    n = len(slopes)
    return [float(slopes[min(t + i, n - 1)]) for i in range(horizon)]

def build_runtime_ref_profile(current_speed, current_gear, future_slopes, vparams, phys_params, mission_target, cfg):
    """
    Lightweight heuristic teacher used to create *served* targets for real-time controllers.
    Uses the same one-step ref physics as training utilities for consistency.
    """
    dt = float(cfg.get("dt", 1.0))
    substeps = int(cfg.get("substeps_ref_sim", 1))
    frac_accel  = cfg.get("ref_torque_accel_fraction", 0.7)
    frac_decel  = cfg.get("ref_torque_decel_fraction", -0.1)
    frac_cruise = cfg.get("ref_torque_cruise_fraction", 0.05)
    target_frac = cfg.get("ref_speed_target_fraction", 1.0)

    rpm_min_heur = cfg.get("ref_rpm_min_shift", 1000.0)
    rpm_max_heur = cfg.get("ref_rpm_max_shift", 2200.0)
    rpm_min_op   = phys_params.get("rpm_min", 600.0)
    rpm_max_op   = cfg.get("rpm_max_op_ref_sim", phys_params.get("rpm_max", 3500.0))
    final_drive_ratio = phys_params.get("final_drive_ratio", 3.42)

    max_pos_tq   = float(phys_params["max_pos_tq"])
    gear_ratios_np = np.array(phys_params["gear_ratios"])
    gear_negs_np   = np.array(phys_params["gear_neg_limits"])

    v = float(current_speed)
    g = int(current_gear)
    ref = []
    sp = float(mission_target) * float(target_frac)

    for s in future_slopes:
        if v < 0.75 * sp:
            tq_nm = frac_accel * max_pos_tq
        elif v > 1.10 * sp:
            tq_nm = frac_decel * max_pos_tq
        else:
            tq_nm = frac_cruise * max_pos_tq

        v, g, _rpm = simulate_one_step_ref_controller(
            current_speed_mps=v, current_gear_idx=g, target_torque_nm=tq_nm, slope_rad=float(s),
            vehicle_params_dict=vparams, gear_ratios_np=gear_ratios_np, gear_neg_limits_np=gear_negs_np,
            max_pos_tq_engine=max_pos_tq, dt=dt, substeps=substeps,
            rpm_min_heuristic=rpm_min_heur, rpm_max_heuristic=rpm_max_heur,
            rpm_min_op=rpm_min_op, rpm_max_op=rpm_max_op,
            max_speed_mps=float(cfg.get("max_speed", 30.0)),
            final_drive_ratio=final_drive_ratio
        )
        ref.append(v)

    # Blend tail gently to mission target (helps terminal fairness)
    k_tail = int(cfg.get("eval_tail_blend_k", 10))
    if k_tail > 0 and len(ref) >= k_tail:
        for i in range(1, k_tail + 1):
            alpha = i / k_tail
            ref[-i] = (1 - alpha) * ref[-i] + alpha * sp
    return ref

# ======================================================================================
# Safety shield (COMSNETS addition)
# ======================================================================================
def safety_shield(tau, brake, gear_idx, current_speed, gear_ratios_tensor, 
                 gear_neg_limits_tensor, max_pos_tq, rpm_min, rpm_max, 
                 wheel_radius, final_drive_ratio, device):
    """
    Deadline-aware safety shield: minimally adjust (gear, τ, brake) to keep RPM 
    within operational envelope when deadline is missed or action is unsafe.
    
    Uses 1-step RPM prediction with current gear and proposed torque.
    If RPM would violate bounds, shift gear by ±1 and clamp torque.
    
    Args:
        tau: Proposed normalized torque [-0.95, 0.95]
        brake: Proposed brake signal [0, 1]
        gear_idx: Proposed gear index
        current_speed: Current vehicle speed (m/s)
        gear_ratios_tensor: Available gear ratios
        gear_neg_limits_tensor: Negative torque limits per gear
        max_pos_tq: Maximum positive engine torque (Nm)
        rpm_min, rpm_max: RPM envelope bounds
        wheel_radius: Wheel radius (m)
        final_drive_ratio: Final drive ratio
        device: torch device
        
    Returns:
        Tuple of (tau_safe, brake_safe, gear_idx_safe)
    """
    # Predict RPM for proposed action
    if current_speed < 0.1:
        rpm_pred = 0.0
    else:
        ratio = gear_ratios_tensor[gear_idx].item()
        rpm_pred = (current_speed / (wheel_radius + 1e-9)) * ratio * final_drive_ratio * (60.0 / (2 * np.pi))
    
    # Check RPM envelope and adjust gear if needed
    gear_idx_safe = gear_idx
    if rpm_pred < rpm_min and gear_idx > 0:
        gear_idx_safe = gear_idx - 1  # Downshift to raise RPM
    elif rpm_pred > rpm_max and gear_idx < (len(gear_ratios_tensor) - 1):
        gear_idx_safe = gear_idx + 1  # Upshift to lower RPM
    
    # Clamp torque to safe range (avoid lugging and overdrive)
    tau_safe = np.clip(tau, -0.1, 0.95)
    
    # Keep brake as-is (already bounded [0,1])
    brake_safe = np.clip(brake, 0.0, 1.0)
    
    return tau_safe, brake_safe, gear_idx_safe


# ======================================================================================
# Simulation core (CPU‑only)
# ======================================================================================
def run_simulation(controller, track_data, config, device, args, feature_mins=None, feature_maxs=None):
    # Per-episode reset if available
    if hasattr(controller, 'reset'):
        try:
            controller.reset()
        except TypeError:
            controller.reset(**{})

    track_len    = len(track_data['slopes'])
    past_context = int(config["past_context_steps"])
    horizon      = int(getattr(controller, 'horizon', config["future_horizon_steps"]))
    num_features = len(feature_mins) if feature_mins is not None else 9  # slope + 6 vp + speed + setpoint

    phys_params  = config["vehicle_physical_params"]
    vparams_dict = track_data['vehicle_params']

    gear_ratios_tensor     = torch.tensor(phys_params["gear_ratios"], device=device, dtype=torch.float32)
    gear_neg_limits_tensor = torch.tensor(phys_params["gear_neg_limits"], device=device, dtype=torch.float32)
    max_pos_tq             = float(phys_params["max_pos_tq"])
    vehicle_mass_tensor    = torch.tensor([vparams_dict['mass']], device=device, dtype=torch.float32)
    wheel_radius_tensor    = torch.tensor([vparams_dict['wheel_radius']], device=device, dtype=torch.float32)

    param_array = np.array([
        vparams_dict['wheel_radius'], vparams_dict['mass'], vparams_dict['rho'],
        vparams_dict['Cd'], vparams_dict['A'], vparams_dict['Crr']
    ], dtype=np.float32)

    current_speed = float(track_data['initial_speed'])
    current_rpm   = 0.0
    rpm_min_op    = float(phys_params.get("rpm_min", 600.0))
    rpm_max_op    = float(config.get("rpm_max_sim", phys_params.get("rpm_max", 3500.0)))
    current_gear  = choose_plausible_start_gear(current_speed, vparams_dict, phys_params, rpm_min_op, rpm_max_op)

    # PIML history window initialization
    history_window = np.zeros((past_context, num_features), dtype=np.float32)
    for i in range(past_context):
        history_window[i, 0]   = float(track_data['slopes'][0])
        history_window[i, 1:7] = param_array
        history_window[i, 7]   = current_speed
        history_window[i, 8]   = float(track_data['mission_target'])

    results = []
    CPU_POWER_W = 65.0  # simple compute-energy proxy
    
    # --------------------------------------------------------------------------------------
    # COMSNETS: Network simulation initialization
    # --------------------------------------------------------------------------------------
    net_profile = get_profile(args.net_profile) if args.net_profile else None
    deadline_ms = args.deadline_ms if args.deadline_ms else (config["dt"] * 1000.0)
    final_drive_ratio = float(config.get("final_drive_ratio", 3.42))
    wheel_radius_val = float(vparams_dict['wheel_radius'])
    
    # Preview state for event-triggered compression
    v_preview_last = None
    tau_last, brake_last, gear_last = 0.0, 0.0, current_gear
    
    for t in range(track_len):
        teacher_profile_step = float(track_data['mission_target_v_profile'][t])
        setpoint             = float(track_data['mission_target'])
        future_slopes = build_future_slopes(track_data['slopes'], t, horizon)

        # Shared runtime preview used to define *served* target
        ref_speeds_horizon = build_runtime_ref_profile(
            current_speed=current_speed,
            current_gear=current_gear,
            future_slopes=future_slopes,
            vparams=vparams_dict,
            phys_params=phys_params,
            mission_target=setpoint,
            cfg=config
        )

        # --- Controller step (CPU-timed) ---
        start_time = time.perf_counter()
        served_target_this_step = None

        # PIML consumes history + vector future (normalized shape)
        if isinstance(controller, PIML_RHC_Controller):
            future_references = np.zeros((horizon, num_features), dtype=np.float32)
            for i in range(horizon):
                future_references[i, 0]   = future_slopes[i]
                future_references[i, 1:7] = param_array
                future_references[i, 7]   = ref_speeds_horizon[i]   # dynamic target
                future_references[i, 8]   = setpoint
            torque_cmd, gear_cmd, brake_cmd = controller.get_action(history_window, future_references)
            served_target_this_step = ref_speeds_horizon[0]

        # Heuristic MPC: pass both scalar and vector target
        elif controller.__class__.__name__.startswith("MPC_Controller_Heuristic"):
            torque_cmd, gear_cmd, brake_cmd = controller.get_action(
                current_speed=current_speed,
                target_speed=ref_speeds_horizon[0],
                current_rpm=current_rpm,
                current_gear=current_gear,
                future_slopes=future_slopes,
                target_speed_profile=ref_speeds_horizon
            )
            served_target_this_step = ref_speeds_horizon[0]

        # acados MPC (if present): same signature as heuristic MPC
        elif controller.__class__.__name__.startswith("MPC_Acados_Controller"):
            torque_cmd, gear_cmd, brake_cmd = controller.get_action(
                current_speed=current_speed,
                target_speed=ref_speeds_horizon[0],
                current_rpm=current_rpm,
                current_gear=current_gear,
                future_slopes=future_slopes,
                target_speed_profile=ref_speeds_horizon
            )
            served_target_this_step = ref_speeds_horizon[0]

        # DP uses the teacher profile (strong baseline)
        elif isinstance(controller, DP_Controller):
            torque_cmd, gear_cmd, brake_cmd = controller.get_action(
                current_speed, teacher_profile_step, current_rpm, current_gear, future_slopes
            )
            served_target_this_step = teacher_profile_step

        # P/PI/PID & Memo: scalar target for the next step
        else:
            scalar_target = ref_speeds_horizon[0]
            torque_cmd, gear_cmd, brake_cmd = controller.get_action(
                current_speed, scalar_target, current_rpm, current_gear, future_slopes
            )
            served_target_this_step = scalar_target

        end_time = time.perf_counter()
        compute_ms = (end_time - start_time) * 1000.0
        
        # --------------------------------------------------------------------------------------
        # COMSNETS: Network simulation and safety shield
        # --------------------------------------------------------------------------------------
        net_ms = 0.0
        bytes_tx_action = 0
        bytes_tx_preview = 0
        preview_update_sent = 0
        deadline_missed = False
        tau_cmd_net, brake_cmd_net, gear_cmd_net = torque_cmd, brake_cmd, int(np.round(gear_cmd))
        served_preview = ref_speeds_horizon  # default: use computed preview
        
        if net_profile is not None:
            # (A) Preview transmission with event-trigger + codec
            v_preview_arr = np.array(ref_speeds_horizon, dtype=np.float32)
            send_preview = event_trigger_threshold(v_preview_arr, v_preview_last, args.preview_event_eps)
            
            if send_preview:
                payload, n_coeffs = encode_preview(v_preview_arr, args.preview_codec_k)
                if not net_profile.uplink_drop():
                    bytes_tx_preview = len(payload)
                    # Emulate uplink+downlink RTT (preview sent to controller/planner)
                    # In practice, the preview is available for next step planning
                    decoded = decode_preview(payload, len(v_preview_arr))
                    if decoded is not None:
                        served_preview = decoded.tolist()
                        v_preview_last = v_preview_arr
                        preview_update_sent = 1
                else:
                    # Drop: keep last preview
                    served_preview = v_preview_last.tolist() if v_preview_last is not None else ref_speeds_horizon
            else:
                # No trigger: reuse last preview
                served_preview = v_preview_last.tolist() if v_preview_last is not None else ref_speeds_horizon
            
            # (B) Action computation + transmission/offload
            bytes_tx_action = net_profile.action_bytes
            
            if args.offload == "mec":
                # MEC offload: add network RTT
                uplink_drop = net_profile.uplink_drop()
                downlink_drop = net_profile.downlink_drop()
                
                if uplink_drop or downlink_drop:
                    # Packet drop: deadline miss, apply hold-last
                    deadline_missed = True
                    tau_cmd_net, brake_cmd_net, gear_cmd_net = tau_last, brake_last, gear_last
                else:
                    net_ms = net_profile.sample_rtt_ms()
            # else: local computation, no network delay
            
            # Check deadline
            effective_ms = compute_ms + net_ms
            if effective_ms > deadline_ms:
                deadline_missed = True
            
            # (C) Apply safety shield if deadline missed
            if deadline_missed:
                if args.shield:
                    tau_cmd_net, brake_cmd_net, gear_cmd_net = safety_shield(
                        torque_cmd, brake_cmd, int(np.round(gear_cmd)),
                        current_speed, gear_ratios_tensor, gear_neg_limits_tensor,
                        max_pos_tq, rpm_min_op, rpm_max_op,
                        wheel_radius_val, final_drive_ratio, device
                    )
                else:
                    # No shield: hold last action
                    tau_cmd_net, brake_cmd_net, gear_cmd_net = tau_last, brake_last, gear_last
        
        # Update last action for next step
        tau_last = tau_cmd_net
        brake_last = brake_cmd_net
        gear_last = gear_cmd_net
        
        # Use network-adjusted commands for physics
        torque_cmd_final = tau_cmd_net
        brake_cmd_final = brake_cmd_net
        gear_cmd_final = gear_cmd_net

        # --- Roll physics one step (same for all controllers) ---
        current_gear = gear_cmd_final
        torque_tensor     = torch.tensor([[float(torque_cmd_final)]], device=device)
        brake_tensor      = torch.tensor([[float(brake_cmd_final)]], device=device)
        gear_probs_tensor = F.one_hot(torch.tensor([current_gear], device=device),
                                      num_classes=len(gear_ratios_tensor)).float()
        speed_tensor      = torch.tensor([current_speed], device=device)
        slope_rad_t       = torch.tensor(float(track_data['slopes'][t]), device=device)

        with torch.no_grad():
            next_speed_t, eng_energy_kwh_dt, _, _, _, _, raw_rpm_last_substep_dt, final_engine_tq_dt = simulate_one_step_soft(
                engine_torque=torque_tensor,
                brake_signal=brake_tensor,
                gear_probs=gear_probs_tensor,
                gear_ratios=gear_ratios_tensor,
                gear_neg_limits=gear_neg_limits_tensor,
                max_pos_tq=max_pos_tq,
                current_speed=speed_tensor,
                wheel_radius=wheel_radius_tensor,
                vehicle_mass=vehicle_mass_tensor,
                ext_slope_force=(vehicle_mass_tensor * 9.81 * torch.sin(slope_rad_t)),
                ext_air_drag=(0.5 * vparams_dict['rho'] * vparams_dict['Cd'] * vparams_dict['A'] * (speed_tensor ** 2)),
                ext_rolling_res=(vehicle_mass_tensor * 9.81 * vparams_dict['Crr'] * torch.cos(slope_rad_t)),
                engine_efficiency_func=calc_energy_efficiency_torch,
                device=device,
                config=config
            )

        compute_joules = float(compute_ms / 1000.0 * CPU_POWER_W)

        # Build results dict with network metrics
        result_dict = {
            "time": t,
            "speed": current_speed,
            "served_target": float(served_target_this_step),
            "teacher_profile": teacher_profile_step,
            "mission_target": setpoint,
            "rpm": float(raw_rpm_last_substep_dt.item()),
            "gear": current_gear,
            "applied_torque": float(final_engine_tq_dt.item()),
            "energy_kwh": float(eng_energy_kwh_dt.item()),
            "compute_ms": compute_ms,
            "compute_joules": compute_joules,
        }
        
        # Add network metrics if network simulation is active
        if net_profile is not None:
            result_dict.update({
                "net_ms": net_ms,
                "effective_ms": compute_ms + net_ms,
                "deadline_miss": int(deadline_missed),
                "bytes_tx_action": bytes_tx_action,
                "bytes_tx_preview": bytes_tx_preview,
                "preview_update_sent": preview_update_sent,
                "deadline_ms": deadline_ms,
            })
        else:
            # Backward compatibility: keep wall_time_ms for compute-only mode
            result_dict["wall_time_ms"] = compute_ms
        
        results.append(result_dict)

        # Advance state for next tick
        current_speed = float(next_speed_t.item())
        current_rpm   = float(raw_rpm_last_substep_dt.item())

        # Slide PIML history window
        if isinstance(controller, PIML_RHC_Controller):
            new_row = np.zeros((num_features,), dtype=np.float32)
            new_row[0]   = float(track_data['slopes'][t])
            new_row[1:7] = param_array
            new_row[7]   = current_speed
            new_row[8]   = setpoint
            history_window = np.roll(history_window, -1, axis=0)
            history_window[-1, :] = new_row

    return pd.DataFrame(results)

# ======================================================================================
# Worker
# ======================================================================================
def evaluate_track(task_args):
    track_idx, scenario_key, track_data, config, args, feature_mins, feature_maxs = task_args

    # CPU-only fairness
    device = torch.device("cpu")
    torch.set_num_threads(1)

    # Try local acados import (in the worker) and silence destructor if present
    try:
        from acados_template import AcadosOcpSolver as _AOS  # noqa: F401
        try: _AOS.__del__ = lambda self: None
        except Exception: pass
        from controllers.mpc_acados_controller import MPC_Acados_Controller
        _has_acados_local = True
    except Exception:
        _has_acados_local = False

    # Instantiate controllers (instances, not factories)
    controllers = {
        "P-Control":     P_Controller(config, args=args),
        "PID":           PID_Controller(config, args=args),
        "MPC-Heuristic": MPC_Controller_HeuristicGear(config, device, track_data, args=args),
        "PIML-RHC":      PIML_RHC_Controller(args.model_path, config, feature_mins, feature_maxs, device, args=args),
        #"DP-Oracle":     DP_Controller(config, track_data),
    }
    if _has_acados_local:
        try:
            controllers["MPC-acados"] = MPC_Acados_Controller(config, device=device, track_data=track_data, args=args)
        except Exception:
            # If acados/casadi missing or solver init failed, skip without noise.
            pass
    if MemoizationController is not None:
        controllers["Memo-LUT"] = MemoizationController(config, track_data, args=args)

    # Harmonize a few classic-controller knobs from config if present
    for n in ("P-Control", "PID"):
        if n in controllers:
            c = controllers[n]
            if hasattr(c, "shift_penalty_rpm"): c.shift_penalty_rpm = max(100.0, getattr(c, "shift_penalty_rpm", 120.0))
            if hasattr(c, "shift_hyst"): c.shift_hyst = max(100.0, getattr(c, "shift_hyst", 150.0))
            if hasattr(c, "min_steps_in_gear"): c.min_steps_in_gear = max(2, getattr(c, "min_steps_in_gear", 3))

    # Run all controllers on this track
    track_results = []
    for name, controller in controllers.items():
        try:
            results_df = run_simulation(controller, track_data, config, device, args, feature_mins, feature_maxs)

            rmse_served   = float(np.sqrt(np.mean((results_df["speed"] - results_df["served_target"]) ** 2)))
            rmse_setpoint = float(np.sqrt(np.mean((results_df["speed"] - results_df["mission_target"]) ** 2)))
            rmse_teacher  = float(np.sqrt(np.mean((results_df["speed"] - results_df["teacher_profile"]) ** 2)))
            rmse_served_p95 = float(np.quantile(np.abs(results_df["speed"] - results_df["served_target"]), 0.95))

            total_shifts = int(results_df["gear"].diff().ne(0).sum())
            shifts_p95 = int(np.quantile(results_df["gear"].diff().abs().fillna(0).to_numpy(), 0.95) > 0)  # proxy

            sim_compute_joules = float(results_df["compute_joules"].sum())
            total_compute_kj = sim_compute_joules / 1000.0

            summary = {
                "Track": track_idx,
                "ScenarioKey": scenario_key,
                "Controller": name,
                "Total Energy (kWh)": float(results_df["energy_kwh"].sum()),
                "RMSE vs ServedTarget (m/s)": rmse_served,
                "RMSE vs Setpoint (m/s)": rmse_setpoint,
                "RMSE vs Teacher (m/s)": rmse_teacher,
                "RMSE ServedTarget p95 (m/s)": rmse_served_p95,
                "Torque Smoothness": float(results_df["applied_torque"].diff().abs().mean()),
                "Total Gear Shifts": total_shifts,
                "Shifts p95 (proxy)": shifts_p95,
                "Compute Energy (kJ)": total_compute_kj,
            }
            
            # Add compute time (backward compatible)
            if "compute_ms" in results_df.columns:
                summary["Compute Time (ms)"] = float(results_df["compute_ms"].mean())
            elif "wall_time_ms" in results_df.columns:
                summary["Compute Time (ms)"] = float(results_df["wall_time_ms"].mean())
            
            # Add network metrics if present
            if "net_ms" in results_df.columns:
                summary.update({
                    "Network Time (ms)": float(results_df["net_ms"].mean()),
                    "Effective Time (ms)": float(results_df["effective_ms"].mean()),
                    "Effective Time p95 (ms)": float(results_df["effective_ms"].quantile(0.95)),
                    "Deadline Miss Rate (%)": float(results_df["deadline_miss"].mean() * 100),
                    "Bytes/Step Action": float(results_df["bytes_tx_action"].mean()),
                    "Bytes/Step Preview": float(results_df["bytes_tx_preview"].mean()),
                    "Preview Update Rate (Hz)": float(results_df["preview_update_sent"].mean() / config["dt"]),
                })
            track_results.append(summary)
        except Exception as e:
            # Keep the pool alive; report the failure and continue
            if getattr(args, "verbose", False):
                print(f"[Worker {os.getpid()}] Controller '{name}' failed on track {track_idx}: {e}", flush=True)
            import traceback; traceback.print_exc()
    return track_results

# ======================================================================================
# Main
# ======================================================================================
def main(args):
    # Load config & prepare environment
    with open(args.config_path, "r") as f:
        config = json.load(f)

    # Make sure acados env is present before we spawn workers
    _ensure_acados_env_from_config(config)
    _try_import_acados_quietly()

    # Choose a safe start method
    try:
        import platform
        target_method = "spawn" if _HAS_ACADOS else "forkserver"
        if platform.system() == "Windows":
            target_method = "spawn"
        if torch.multiprocessing.get_start_method(allow_none=True) != target_method:
            torch.multiprocessing.set_start_method(target_method, force=True)
    except Exception:
        pass

    # Paths & seeds
    paths = config.get("paths", {})
    base = Path(paths.get("base_project_dir", ".")).resolve()
    config_dir = base / paths.get("config_dir", "config")
    plots_dir  = base / paths.get("plots_dir", "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    set_seeds(config.get("seed", 42))

    # feature stats
    feature_mins = torch.load(config_dir / paths.get("feature_mins_filename", "feature_mins.pt")).numpy()
    feature_maxs = torch.load(config_dir / paths.get("feature_maxs_filename", "feature_maxs.pt")).numpy()

    # Build tasks (tracks × scenarios)
    all_tasks = []
    track_counter = 0
    scenarios_to_test = {
        "Stage1_Gentle": "Stage 1: Gentle Introduction",
        "Stage2_StopGoHills": "Stage 2: Stop, Go, and Hills",
        "Stage3_Complex": "Stage 3: Full Complexity",
    }

    for scenario_key, stage_name in scenarios_to_test.items():
        print(f"Generating data for Scenario: {stage_name} ...")
        stage_cfg = next((s for s in config["curriculum_stages"] if s["stage_name"] == stage_name), {})
        eval_stage_cfg = copy.deepcopy(config)
        if stage_cfg.get("data_gen_params_override"):
            eval_stage_cfg["data_generation_params"].update(stage_cfg["data_gen_params_override"])

        # Track length to evaluate
        track_len_eval = args.track_len or config.get("evaluation_rhc_params", {}).get("rhc_eval_track_len", 100)

        slopes, ref_speeds, vparams, starts, missions = generate_sequences_consistent(
            n_samples=args.num_tracks, track_length=track_len_eval, config_data=eval_stage_cfg
        )

        for s, ref, v, st, m in zip(slopes, ref_speeds, vparams, starts, missions):
            track_data = {
                "slopes": s,
                "vehicle_params": v,
                "initial_speed": float(st),
                "mission_target": float(m),
                "mission_target_v_profile": ref
            }
            all_tasks.append((track_counter, scenario_key, track_data, config, args, feature_mins, feature_maxs))
            track_counter += 1

    # Splash acados status once
    if _HAS_ACADOS:
        print("acados detected: will attempt to evaluate MPC-acados alongside other controllers.")
    else:
        print(f"[INFO] MPC-acados disabled: {str(_ACADOS_IMPORT_ERR) if _ACADOS_IMPORT_ERR else 'not installed'}")

    print(f"\n--- Starting Evaluation on {len(all_tasks)} tracks using {args.workers} workers ---")

    # Parallel evaluation
    all_results = []
    with torch.multiprocessing.Pool(processes=args.workers) as pool:
        for result_chunk in tqdm(pool.imap_unordered(evaluate_track, all_tasks), total=len(all_tasks)):
            all_results.extend(result_chunk)

    if not all_results:
        print("No results produced — exiting.")
        return

    df = pd.DataFrame(all_results)
    long_path = plots_dir / "evaluation_results_long.csv"
    df.to_csv(long_path, index=False)
    print(f"\n💾 Detailed per-track results saved to: {long_path}")

    # Aggregates: mean±std and p95
    agg_cols = [
        "Total Energy (kWh)", "RMSE vs ServedTarget (m/s)", "RMSE vs Setpoint (m/s)", "RMSE vs Teacher (m/s)",
        "RMSE ServedTarget p95 (m/s)", "Torque Smoothness", "Total Gear Shifts", "Shifts p95 (proxy)",
        "Compute Time (ms)", "Compute Energy (kJ)"
    ]
    
    # Add network columns if present
    if "Network Time (ms)" in df.columns:
        agg_cols.extend([
            "Network Time (ms)", "Effective Time (ms)", "Effective Time p95 (ms)",
            "Deadline Miss Rate (%)", "Bytes/Step Action", "Bytes/Step Preview", "Preview Update Rate (Hz)"
        ])
    
    g = df.groupby(["ScenarioKey", "Controller"])[agg_cols]
    mean = g.mean().round(3)
    std  = g.std().fillna(0).round(3)
    p95  = g.quantile(0.95).round(3)

    display_mean_std = (mean.astype(str) + " ± " + std.astype(str))
    print("\n--- Aggregate (Mean ± Std) ---\n")
    try:
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 180):
            print(display_mean_std.to_string())
    except Exception:
        print(display_mean_std)

    print("\n--- Aggregate p95 ---\n")
    try:
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 180):
            print(p95.to_string())
    except Exception:
        print(p95)

    # Save summaries
    (plots_dir / "evaluation_summary_mean_std.csv").write_text(display_mean_std.to_csv())
    p95.to_csv(plots_dir / "evaluation_summary_p95.csv")
    print(f"\n💾 Summary (mean±std) saved to: {plots_dir / 'evaluation_summary_mean_std.csv'}")
    print(f"💾 Summary (p95) saved to: {plots_dir / 'evaluation_summary_p95.csv'}")
    print("\n✅ Evaluation finished successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robust and Fair RHC Evaluation (Predictive Cruise).")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model_overall.pth", help="Path to trained PIML-RHC model.")
    parser.add_argument("--config_path", type=str, default="config/config.json", help="Path to config JSON.")
    parser.add_argument("--num_tracks", type=int, default=10, help="Tracks per scenario.")
    parser.add_argument("--track_len", type=int, default=None, help="Override track length.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="Parallel workers.")
    parser.add_argument("--verbose", action="store_true", help="Print per-controller errors in workers.")
    
    # COMSNETS network evaluation parameters
    parser.add_argument("--net_profile", type=str, default=None, 
                        choices=list(PROFILES.keys()), 
                        help="Network profile for simulation (None=compute-only baseline)")
    parser.add_argument("--deadline_ms", type=float, default=None, 
                        help="Control deadline in ms (None uses dt*1000 from config)")
    parser.add_argument("--preview_codec_k", type=int, default=8,
                        help="Number of DCT coefficients to keep in preview compression")
    parser.add_argument("--preview_event_eps", type=float, default=0.2,
                        help="Event trigger threshold for preview updates (m/s, inf-norm)")
    parser.add_argument("--offload", type=str, default="local", choices=["local", "mec"],
                        help="Computation offload mode: local (ECU) or mec (edge)")
    parser.add_argument("--shield", action="store_true",
                        help="Enable deadline-aware safety shield")
    
    args = parser.parse_args()
    main(args)
