import random
import numpy as np

class NetworkProfile:
    def __init__(self, name, rtt_mean, rtt_jitter, packet_loss_prob, action_bytes=1024):
        self.name = name
        self.rtt_mean = rtt_mean
        self.rtt_jitter = rtt_jitter
        self.packet_loss_prob = packet_loss_prob
        self.action_bytes = action_bytes  # Approximate size of action packet

    def sample_rtt_ms(self):
        """Sample a round-trip time with jitter."""
        if self.rtt_jitter <= 0:
            return self.rtt_mean
        delay = np.random.normal(self.rtt_mean, self.rtt_jitter / 2.0) # 2 std devs ~ 95% within jitter
        return max(0.1, delay)

    def uplink_drop(self):
        """Bernoulli trial for uplink packet drop."""
        return random.random() < self.packet_loss_prob

    def downlink_drop(self):
        """Bernoulli trial for downlink packet drop."""
        return random.random() < self.packet_loss_prob

# Define standard profiles
PROFILES = {
    "wired-lab": NetworkProfile("wired-lab", rtt_mean=0.1, rtt_jitter=0.0, packet_loss_prob=0.0),
    "tsn-1gbps": NetworkProfile("tsn-1gbps", rtt_mean=1.0, rtt_jitter=0.1, packet_loss_prob=0.0),
    "nrv2x-20ms": NetworkProfile("nrv2x-20ms", rtt_mean=20.0, rtt_jitter=5.0, packet_loss_prob=0.001),
    "nrv2x-50ms": NetworkProfile("nrv2x-50ms", rtt_mean=50.0, rtt_jitter=10.0, packet_loss_prob=0.01),
    "lte-v2i-100ms": NetworkProfile("lte-v2i-100ms", rtt_mean=100.0, rtt_jitter=20.0, packet_loss_prob=0.02),
}

def get_profile(name):
    return PROFILES.get(name)

