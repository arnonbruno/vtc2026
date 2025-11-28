#!/bin/bash

# setup_hil_network.sh
# Helper script to apply Traffic Control (tc) rules for HIL network emulation.

INTERFACE="eno1"  # Change this if your interface is different (e.g., enp3s0)

function reset_network() {
    echo "Resetting network on $INTERFACE..."
    sudo tc qdisc del dev $INTERFACE root 2>/dev/null
}

function set_profile_wired() {
    reset_network
    echo "Applied Profile: Wired Lab (No artificial delay/loss)"
}

function set_profile_nrv2x_20ms() {
    reset_network
    # 20ms mean delay (so 10ms one-way? No, netem delay is added to egress. 
    # If we want RTT of 20ms, we add 20ms here if we assume the other side is instant.
    # Or 10ms if we do it on both sides. 
    # Assuming we only control the Workstation egress, and RPi is just a client.
    # We will apply the full RTT delay here for simplicity, or RTT/2 if we assume symmetric?
    # Sim uses RTT. 'tc netem delay' adds delay to outgoing packets. 
    # If we ping, we get that delay. 
    # So 'delay 20ms' results in 20ms RTT addition (plus physical latency).
    echo "Applying Profile: NR-V2X (20ms RTT, 5ms jitter, 0.1% loss)..."
    sudo tc qdisc add dev $INTERFACE root netem delay 20ms 5ms distribution normal loss 0.1%
}

function set_profile_nrv2x_50ms() {
    reset_network
    echo "Applying Profile: NR-V2X Congested (50ms RTT, 10ms jitter, 1.0% loss)..."
    sudo tc qdisc add dev $INTERFACE root netem delay 50ms 10ms distribution normal loss 1.0%
}

function set_profile_lte() {
    reset_network
    echo "Applying Profile: LTE V2I (100ms RTT, 20ms jitter, 2.0% loss)..."
    sudo tc qdisc add dev $INTERFACE root netem delay 100ms 20ms distribution normal loss 2.0%
}

function start_blackout() {
    # Don't reset, just change to 100% loss to keep other settings (or just replace)
    # replacing is safer to ensure 100% loss
    # But if we want to simulate "tunnel", we might want to keep delay? 
    # Doesn't matter if packets are lost.
    echo "!!! STARTING BLACKOUT (100% LOSS) !!!"
    sudo tc qdisc change dev $INTERFACE root netem loss 100%
}

function stop_blackout_restore_lte() {
    echo "Restoring LTE profile..."
    sudo tc qdisc change dev $INTERFACE root netem delay 100ms 20ms distribution normal loss 2.0%
}

# Parse command line arguments
case "$1" in
    wired)
        set_profile_wired
        ;;
    nrv2x-20)
        set_profile_nrv2x_20ms
        ;;
    nrv2x-50)
        set_profile_nrv2x_50ms
        ;;
    lte)
        set_profile_lte
        ;;
    blackout)
        start_blackout
        ;;
    reset)
        reset_network
        ;;
    *)
        echo "Usage: $0 {wired|nrv2x-20|nrv2x-50|lte|blackout|reset}"
        exit 1
        ;;
esac

