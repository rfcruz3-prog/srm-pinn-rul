"""
generate_synthetic.py - Dataset sintetico usando SRM en Python (sin PLECS).
Para cada rodamiento:
  1. Simula el SRM una vez para extraer el regimen estacionario (snapshot patron).
  2. Lo replica como snapshots consecutivos, amplificando la corriente con
     el daño acumulado (acoplamiento rodamiento -> motor).
  3. Acumula daño via Palmgren-Miner en bearing_model hasta D=1.
"""
import numpy as np
from pathlib import Path
from tqdm import tqdm

from drive_params  import DriveParams, summary
from srm_motor     import simulate_run, MotorParams
from bearing_model import BearingParams, integrate_degradation


# ===== Configuracion =====
OUT_DIR       = Path("data/synthetic")
N_BEARINGS    = 40
SIM_DURATION  = 0.3          # s simulados del SRM por rodamiento
SEG_DUR       = 0.1          # s por snapshot (igual que PRONOSTIA)
MAX_SNAPS     = 200          # tope de snapshots por rodamiento
COUPLING      = 0.5          # ganancia daño -> amplitud de corriente
TA_ACCEL      = 5e6         # factor de aceleracion del daño (sintetico)
SEED          = 42

OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_one_bearing(drive):
    """Simula motor UNA vez, luego replica snapshots con daño creciente."""
    mp = MotorParams()
    sim = simulate_run(drive, duration=SIM_DURATION, mp=mp)
    dt  = mp.dt
    fs  = int(1.0 / dt)
    L_snap = int(SEG_DUR * fs)

    # Snapshot estacionario (ultimos 100 ms)
    i_stat = sim['i_abcd'][-L_snap:].astype(np.float32)   # (L_snap, 4)
    w_stat = sim['omega'][-L_snap:].astype(np.float32)

    bp = BearingParams(TA=TA_ACCEL)
    snaps = np.zeros((MAX_SNAPS, L_snap, 5), dtype=np.float32)
    D_s   = np.zeros(MAX_SNAPS, dtype=np.float32)
    rul_s = np.zeros(MAX_SNAPS, dtype=np.float32)

    D_accum = 0.0
    n_valid = 0
    for n in range(MAX_SNAPS):
        gain  = 1.0 + COUPLING * D_accum
        i_win = i_stat * gain
        _, D_win, _ = integrate_degradation(i_win, w_stat, dt, bp)
        D_accum = min(1.0, D_accum + D_win[-1])

        snaps[n, :, :4] = i_win
        snaps[n, :, 4]  = w_stat
        D_s[n]   = D_accum
        rul_s[n] = 1.0 - D_accum
        n_valid = n + 1
        if D_accum >= 1.0:
            break

    return snaps[:n_valid], D_s[:n_valid], rul_s[:n_valid]


if __name__ == "__main__":
    print("Generando dataset ...")
    rng_master = np.random.default_rng(SEED)
    for i in tqdm(range(N_BEARINGS), desc="rodamientos"):
        rng = np.random.default_rng(SEED + i)
        drive = DriveParams(
            w_ref_rpm = float(rng.choice([300, 400, 500, 600])),
            Tl_set    = float(rng.uniform(3.0, 5.0)),
        )
        snaps, D, rul = generate_one_bearing(drive)
        np.savez_compressed(
            OUT_DIR / f"synthetic_bearing_{i+1:02d}.npz",
            snaps=snaps, D=D, rul=rul,
            w_rpm=drive.w_ref_rpm, Tl=drive.Tl_set, TA=TA_ACCEL,
        )
    print(f"\nListo: {N_BEARINGS} rodamientos en {OUT_DIR}")