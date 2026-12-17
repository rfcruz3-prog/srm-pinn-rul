"""
Gemelo Python de drive_params.m -- sin fallo ITSC.

Mantener en sincronia con el drive_params.m del PLECS en modo sin fallo.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class DriveParams:
    # --- Punto de operacion ---
    w_ref_rpm: float = 400.0        # referencia de velocidad [rpm]
    Tl_set: float = 4.8             # par de carga [N m]
    lim_A: float = 2.5              # limite RMS del governor [A]
    arm: str = "GOV"                # OFF | TRIP | GOV | NOPROT

    # --- Motor SRM 4 fases (SM-13530-KL01) ---
    R: float = 9.1                  # resistencia de fase [ohm]
    J_m: float = 5e-3               # inercia del rotor [kg m^2]
    B_m: float = 5e-4               # friccion viscosa [N m s]

    # --- Control PI de velocidad ---
    wc_Hz: float = 5.0              # ancho de banda del lazo [Hz]
    kt_est: float = 0.2             # torque constant promedio [N m/A]

    # --- Conduccion ---
    th_on_h: float = 33.0           # [deg] inicio
    th_off_h: float = 52.0          # [deg] fin

    # --- Tiempos ---
    T_ep: float = 0.08              # [s] ventana termica
    T_stop: float = 2.0             # [s] stop time

    @property
    def w_ref(self) -> float:
        return self.w_ref_rpm * 2 * np.pi / 60

    @property
    def Kp_w(self) -> float:
        wc = 2 * np.pi * self.wc_Hz
        return self.J_m * wc / self.kt_est

    @property
    def Ki_w(self) -> float:
        wc = 2 * np.pi * self.wc_Hz
        return self.Kp_w * wc / 4


def summary(p: DriveParams) -> str:
    return (f"w_ref={p.w_ref_rpm:.0f} rpm ({p.w_ref:.1f} rad/s), "
            f"Tl={p.Tl_set:.2f} N m | J={p.J_m:.1e}, B={p.B_m:.1e} | "
            f"Kp_w={p.Kp_w:.3f}, Ki_w={p.Ki_w:.3f}")


if __name__ == "__main__":
    print(summary(DriveParams()))
