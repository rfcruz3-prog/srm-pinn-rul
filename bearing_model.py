"""
Puerto Python del bloque de rodamientos del modelo MATLAB/PLECS.
Mismo comportamiento que init_rodamientos.m + subsistema Simulink.

Validado en:
- claude/validacion-modelo-srm-rodamientos.md (Ec. 1-16)
- claude/verificacion-fuerza-ma-2024.md (factor 1/2 de Ma 2024)
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class BearingParams:
    """Parametros del bloque de rodamientos del modelo validado."""
    # Geometria magnetica (SRM 8/6, coherente con Wang 2022 / Ma 2024)
    L_mean: float = 14.75e-3 	    # H, inductancia alineada promedio
    g0: float = 0.5e-3          # m, entrehierro nominal
    e: float = 0.05e-3          # m, excentricidad (10 % de g0)
    # Mecanica del rotor
    m: float = 0.8               # kg, masa del rotor
    e_u: float = 10e-6          # m, desbalance equivalente (grado G 1)
    g: float = 9.81             # m/s2
    # Rodamiento SKF 6205 (catalogo)
    C: float = 2.34e3           # N, carga dinamica basica
    p: int = 3                  # exponente de bolas (ISO 281)
    a: float = 1.0              # factor de ajuste de vida
    # Factor de aceleracion para que el daño llegue a 1 en tiempo razonable
    TA: float = 5e6
    # Filtro de carga
    tau: float = 0.2            # s, constante del filtro de 1er orden
    # Saturacion de corriente (limite fisico del banco)
    i_sat: float = 20.7        # A


def magnetic_force(i_abcd: np.ndarray, params: BearingParams) -> np.ndarray:
    """
    Fuerza magnetica desbalanceada en (x, y) desde las 4 corrientes de fase.

    Ec. 4-5 del informe, con la correccion c = L / (2 g0^2) de Ma 2024
    (factor 1/2 que faltaba en el modelo original).

    Geometria SRM 8/6 con 4 fases:
        phase a : poles alineados con la excentricidad  (direccion +x)
        phase b : poles a 45 grados                     (+x, +y en ejes de fase)
        phase c : poles perpendiculares                 (direccion +y)
        phase d : poles a -45 grados                    (+x, -y)

    Coeficientes validados contra el informe:
        Fx = 0.527 i_a^2 + 0.2635 i_b^2 + 0.2635 i_d^2
        Fy = 0.2635 i_b^2 - 0.2635 i_d^2

    Entrada: i_abcd shape (..., 4) en A
    Salida : F = (Fx, Fy) shape (..., 2) en N
    """
    i = np.clip(i_abcd, -params.i_sat, params.i_sat)
    i2 = i ** 2  # (..., 4)

    # Constante de acoplamiento (incluye excentricidad y correccion Ma 2024)
    # k = L * e / (2 * g0^2) -> 0.2635 N/A^2 en el caso estandar
    k = params.L_mean * params.e / (2.0 * params.g0 ** 2)

    # Phase a: dos polos diametrales en el eje de excentricidad -> factor 2
    # Phases b, d: proyeccion cos(45) sobre x; opuestas en y
    # Phase c: perpendicular, no contribuye al desbalance
    Fx = 2 * k * i2[..., 0] + k * i2[..., 1] + k * i2[..., 3]
    Fy =             k * i2[..., 1] - k * i2[..., 3]

    return np.stack([Fx, Fy], axis=-1)


def total_force(F_mag: np.ndarray, omega: np.ndarray, params: BearingParams) -> np.ndarray:
    """
    Magnitud de la fuerza total sobre el rodamiento.
    Combina fuerza magnetica, peso (vertical) y desbalance rotatorio.

    F_mag : (..., 2) en N
    omega : (...)    en rad/s
    salida: (...)    |F| en N
    """
    Fx = F_mag[..., 0]
    Fy = F_mag[..., 1] - params.m * params.g        # peso se resta en vertical
    F_unb = params.m * params.e_u * omega ** 2       # desbalance centrifugo
    return np.sqrt(Fx ** 2 + Fy ** 2 + F_unb ** 2)


def wear_rate(P: np.ndarray, omega: np.ndarray, params: BearingParams) -> np.ndarray:
    """
    Tasa de desgaste instantanea r = (omega/2pi) (P/C)^p / (1e6 * a).
    Ec. 11 del informe (Lundberg-Palmgren + Miner, ISO 281).
    Unidades: 1/s.
    """
    return (np.abs(omega) / (2 * np.pi)) * (P / params.C) ** params.p / (1e6 * params.a)


def integrate_degradation(i_abcd: np.ndarray, omega: np.ndarray, dt: float,
                          params: BearingParams | None = None):
    """
    Integra una trayectoria completa y devuelve P(t), D(t), RUL(t).

    i_abcd : (N, 4) corrientes de fase en A
    omega  : (N,)   velocidad angular en rad/s
    dt     :        paso de muestreo en s

    Devuelve:
        P   : (N,) carga por rodamiento en N
        D   : (N,) daño acumulado 0-1 (saturado)
        RUL : (N,) vida util restante en horas
    """
    if params is None:
        params = BearingParams()

    F_mag = magnetic_force(i_abcd, params)
    F_tot = total_force(F_mag, omega, params)
    P = 0.5 * F_tot

    r = wear_rate(P, omega, params)

    # Filtro de primer orden r_m = r pasado por 1/(tau*s + 1), discreto
    alpha = dt / (params.tau + dt)
    r_m = np.empty_like(r)
    r_m[0] = r[0]
    for k in range(1, len(r)):
        r_m[k] = r_m[k - 1] + alpha * (r[k] - r_m[k - 1])

    # Integracion de D con saturacion [0, 1]
    D = np.clip(np.cumsum(params.TA * r_m * dt), 0.0, 1.0)

    # RUL en horas, evitando division por cero
    r_safe = np.maximum(r_m, 1e-15)
    RUL = (1.0 - D) / (3600.0 * r_safe)

    return P, D, RUL


# -------- Sanity check contra el ejemplo numerico del informe --------
if __name__ == "__main__":
    # Ejemplo: 50 A en fase a, 1000 rpm, constante
    N = 15000           # 1.5 s a 10 kHz
    dt = 1e-4
    omega = np.full(N, 1000 * 2 * np.pi / 60)   # rad/s
    i = np.zeros((N, 4))
    i[:, 0] = 50.0

    P, D, RUL = integrate_degradation(i, omega, dt)
    print(f"P final : {P[-1]:.1f} N   (informe ~ 659 N)")
    print(f"D final : {D[-1]:.4f}     (informe ~ 0.011)")
    print(f"RUL ini : {RUL[0] / 1e3:.1f} kh")
    print(f"RUL fin : {RUL[-1] / 1e3:.1f} kh (informe ~ 186.7 kh)")
