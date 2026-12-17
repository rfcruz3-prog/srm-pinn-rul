"""
srm_motor.py - Simulador autocontenido del SRM 8/6 con convertidor asimetrico,
chopping por histeresis y control PI de velocidad.

Reemplaza al PLECS para generar corrientes realistas en Python puro.
Produce formas de onda muy parecidas a las del PLECS: rampas inductivas
durante conduccion + chopping (dientes de sierra) alrededor de I_ref.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
from dataclasses import dataclass
from drive_params import DriveParams


# ===== Geometria SRM 8/6 =====
N_ROTOR_POLES    = 6
N_PHASES         = 4
POLE_PITCH_DEG   = 360.0 / N_ROTOR_POLES      # 60 deg mec = un paso de polo
PHASE_OFFSET_DEG = POLE_PITCH_DEG / N_PHASES  # 15 deg mec entre fases
RAMP_DEG         = POLE_PITCH_DEG / 2.0       # 30 deg mec = subida (o bajada)


@dataclass
class MotorParams:
    """Parametros del motor y convertidor. Valores por defecto SM-13530-KL01."""
    L_min: float      = 1.0e-3     # H, inductancia desalineada
    L_max: float      = 14.75e-3   # H, inductancia alineada (Ma 2024)
    V_bus: float      = 311.0      # V, bus DC (220 Vrms * sqrt(2))
    hist_band: float  = 0.3        # A, banda de histeresis del chopping
    i_sat: float      = 20.7       # A, saturacion de corriente (limite I_ref)
    dt: float         = 1.0e-5     # s, timestep (100 kHz) 


def _L_and_dL(theta_phase_deg: float, mp: MotorParams):
    """
    Perfil triangular de inductancia y su derivada para UNA fase.
    theta_phase_deg esta en [0, 60) mec.
      [0, 30):  rotor alejandose de alineacion -> L baja, dL/dtheta < 0
      [30, 60): rotor acercandose a alineacion -> L sube, dL/dtheta > 0  (torque motor)
    """
    x = theta_phase_deg % POLE_PITCH_DEG
    slope_per_rad = (mp.L_max - mp.L_min) / np.deg2rad(RAMP_DEG)
    if x < RAMP_DEG:
        L  = mp.L_max - (mp.L_max - mp.L_min) * x / RAMP_DEG
        dL = -slope_per_rad
    else:
        L  = mp.L_min + (mp.L_max - mp.L_min) * (x - RAMP_DEG) / RAMP_DEG
        dL = +slope_per_rad
    return L, dL


def simulate_run(drive: DriveParams,
                 duration: float = 0.5,
                 mp: MotorParams = None,
                 start_at_ref_speed: bool = True):
    """
    Simula el SRM durante 'duration' segundos con integrador Euler explicito.
    Devuelve dict con arrays numpy: t, i_abcd (N,4), omega, theta.
    """
    if mp is None:
        mp = MotorParams()

    dt     = mp.dt
    N      = int(duration / dt)
    th_on  = drive.th_on_h
    th_off = drive.th_off_h

    # --- Estado ---
    i       = np.zeros(N_PHASES)
    omega   = drive.w_ref if start_at_ref_speed else 0.0
    theta   = 0.0
    err_int = 0.0

    # --- Salidas ---
    out_i     = np.zeros((N, N_PHASES), dtype=np.float32)
    out_omega = np.zeros(N, dtype=np.float32)
    out_theta = np.zeros(N, dtype=np.float32)

    err_int_max = mp.i_sat / max(drive.Ki_w, 1e-9)

    for n in range(N):
        theta_deg = np.rad2deg(theta)

        # --- PI de velocidad ---
        err = drive.w_ref - omega
        err_int = max(-err_int_max, min(err_int + err * dt, err_int_max))
        I_ref = max(0.0, min(drive.Kp_w * err + drive.Ki_w * err_int, mp.i_sat))

        # --- Por fase: tension -> corriente -> par ---
        T_total = 0.0
        for k in range(N_PHASES):
            th_phase = (theta_deg - k * PHASE_OFFSET_DEG) % POLE_PITCH_DEG
            L, dL = _L_and_dL(th_phase, mp)

            if th_on <= th_phase <= th_off:
                # Fase encendida: chopping por histeresis
                if i[k] < I_ref - mp.hist_band:
                    V = +mp.V_bus
                elif i[k] > I_ref + mp.hist_band:
                    V = -mp.V_bus
                else:
                    V = 0.0  # freewheel
            else:
                # Fase apagada: demagnetizar corriente residual
                if i[k] > 0:
                    V = -mp.V_bus
                else:
                    V = 0.0
                    i[k] = 0.0

            # di/dt = (V - R*i - i*dL*omega) / L
            di_dt = (V - drive.R * i[k] - i[k] * dL * omega) / max(L, 1e-9)
            i[k] += di_dt * dt
            if i[k] < 0:
                i[k] = 0.0

            T_total += 0.5 * i[k] ** 2 * dL

        # --- Mecanica ---
        dw_dt = (T_total - drive.Tl_set - drive.B_m * omega) / drive.J_m
        omega += dw_dt * dt
        theta += omega * dt

        out_i[n]     = i
        out_omega[n] = omega
        out_theta[n] = theta

    return {
        't':      np.arange(N) * dt,
        'i_abcd': out_i,
        'omega':  out_omega,
        'theta':  out_theta,
        'V_bus':  mp.V_bus,
    }


# ===== Smoke test =====
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # Mismas condiciones que Simulink
    drive = DriveParams(w_ref_rpm=400, Tl_set=4.8)
    print(f"Simulando SRM: w_ref={drive.w_ref_rpm:.0f} rpm, Tl={drive.Tl_set:.2f} N*m")
    sim = simulate_run(drive, duration=2.0, start_at_ref_speed=False)

    t_s    = sim['t']
    rpm    = sim['omega'] * 60 / (2*np.pi)
    i_abcd = sim['i_abcd']

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    # --- Panel 1: velocidad completa ---
    axes[0].plot(t_s, rpm, color='gold', lw=0.6)
    axes[0].axhline(drive.w_ref_rpm, color='r', ls='--', lw=0.8, alpha=0.6, label='ref')
    axes[0].set_xlabel('t [s]'); axes[0].set_ylabel('omega [rpm]')
    axes[0].set_title(f"Velocidad - {drive.w_ref_rpm:.0f} rpm, {drive.Tl_set:.2f} N·m")
    axes[0].grid(alpha=0.3); axes[0].legend()
    axes[0].set_xlim(0, 2); axes[0].set_ylim(300, 420)

    # --- Panel 2: corrientes completas de 2 s ---
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = ['i_a', 'i_b', 'i_c', 'i_d']
    for k in range(4):
        axes[1].plot(t_s, i_abcd[:, k], color=colors[k], lw=0.3, label=labels[k])
    axes[1].set_xlabel('t [s]'); axes[1].set_ylabel('corriente [A]')
    axes[1].set_title("Corrientes de fase (2 s completos)")
    axes[1].grid(alpha=0.3); axes[1].legend(ncol=4, fontsize=9, loc='upper right')
    axes[1].set_xlim(0, 0.4)

    plt.tight_layout(); plt.show()