"""Commercial edge platforms costed with the same $/Mtok methodology as our SoC.

Inputs are from docs/research/cost_energy_inputs.md (prices Oct 2026, measured
llama.cpp / vendor decode rates for 7-8B 4-bit models).  Decode rates are
re-scaled to the target model's bytes/token (decode is bandwidth bound), so all
platforms are compared on the same model (Qwen3.5-9B @ Q4 = 4.46 GB/token)
without speculative decoding, and separately with it where noted.
"""
from dataclasses import dataclass

from hw import ELEC_USD_PER_KWH
from dse import LIFETIME_S


@dataclass
class Platform:
    name: str
    price_usd: float      # retail device price
    bw_gbs: float         # peak memory bandwidth
    ref_tps: float        # measured decode tok/s
    ref_gb: float         # bytes/token of the measured model (GB)
    power_w: float        # system power while decoding
    note: str = ""


# measured references (see research doc for sources)
PLATFORMS = [
    Platform("Apple Mac mini M4 (16GB)", 799, 120, 24.1, 3.56, 25, "llama.cpp Q4_0 Llama-2-7B"),
    Platform("Apple Mac mini M4 Pro (24GB)", 1399, 273, 50.7, 3.56, 45, "llama.cpp Q4_0 Llama-2-7B"),
    Platform("NVIDIA Jetson Orin Nano Super", 399, 102, 19.1, 4.6, 20, "MLC INT4 Llama-3.1-8B"),
    Platform("NVIDIA Jetson AGX Thor", 5499, 273, 41.3, 4.6, 100, "vLLM Llama-3.1-8B, batch 1"),
    Platform("AMD Strix Halo (Framework 128GB)", 2459, 256, 47.3, 4.1, 90, "llama.cpp Q4_K_M Llama-2-7B"),
    Platform("Rockchip RK3588 SBC", 150, 34, 4.3, 7.5, 8, "RKLLM W8A8 ~7B"),
]


def scaled_tps(p: Platform, target_gb: float) -> float:
    return p.ref_tps * p.ref_gb / target_gb


def usd_per_mtok(price, tps, power_w, util=0.5):
    capex = price / (LIFETIME_S * util) / tps
    energy = power_w / tps / 3.6e6 * ELEC_USD_PER_KWH
    return (capex + energy) * 1e6


if __name__ == "__main__":
    tgt = 4.46
    print(f"{'platform':38s} {'$':>6s} {'tok/s':>6s} {'J/tok':>6s} {'$/Mtok':>8s}")
    for p in PLATFORMS:
        t = scaled_tps(p, tgt)
        print(f"{p.name:38s} {p.price_usd:6.0f} {t:6.1f} {p.power_w / t:6.2f} {usd_per_mtok(p.price_usd, t, p.power_w):8.4f}")
