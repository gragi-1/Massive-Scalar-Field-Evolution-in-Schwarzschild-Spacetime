"""Flat Klein-Gordon modal validation, in dimensionless variables.

Phi_tt = Phi_xx - mu**2 Phi, with periodicity and zero initial velocity.
The scheme uses second-order centered differences in space and time.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class ModeRun:
    n: int
    mode: int
    h: float
    dt: float
    stability_number: float
    omega_exact: float
    omega_discrete: float
    x: np.ndarray
    time: np.ndarray
    modal: np.ndarray
    l2_error: np.ndarray
    final_field: np.ndarray
    initial_field: np.ndarray
    field_history: np.ndarray | None = None


def periodic_acceleration(field, h, potential):
    """Return D_xx field - V field with the two neighbors wrapped around."""
    return (np.roll(field, -1) - 2 * field + np.roll(field, 1)) / h**2 - potential * field


def periodic_energy(previous, current, h, dt, potential):
    """Conserved energy of the centered scheme at a half step."""
    velocity = (current - previous) / dt
    return h * (velocity @ velocity - periodic_acceleration(current, h, potential) @ previous)


def evolve_mode(n, mode, *, mu=0.7, length=2 * math.pi,
                amplitude=1.0, final_time=20.0, safety=0.8, record=False):
    """Evolve the full periodic grid and measure its modal amplitude.

    Taylor expansion with the spatially discrete acceleration gives the first step.
    safety keeps dt*sqrt(mu**2 + 4/h**2) below 2.
    """
    if not isinstance(n, int) or n < 8:
        raise ValueError("n must be an integer >= 8")
    if not isinstance(mode, int) or not 0 <= mode < n / 2:
        raise ValueError("The mode must be resolved and below Nyquist")
    if not all(math.isfinite(v) for v in (mu, length, amplitude, final_time, safety)):
        raise ValueError("Parameters must be finite")
    if mu <= 0 or length <= 0 or final_time <= 0 or not 0 < safety < 1:
        raise ValueError("Require mu,L,T>0 and 0<safety<1")
    h = length / n
    x = np.arange(n) * h
    k = 2 * math.pi * mode / length
    dt_bound = 2 / math.sqrt(mu * mu + 4 / (h * h))
    steps = max(2, math.ceil(final_time / (safety * dt_bound)))
    dt = final_time / steps
    stability_number = dt * math.sqrt(mu * mu + 4 / (h * h))
    if not stability_number < 2:
        raise ValueError("The time step lies outside the strict stability region")
    time = np.arange(steps + 1) * dt
    basis = np.cos(k * x)
    basis_norm2 = float(basis @ basis)
    initial = amplitude * basis
    omega_exact = math.sqrt(k * k + mu * mu)
    omega_h = math.sqrt(mu * mu + 4 * math.sin(k * h / 2) ** 2 / (h * h))
    omega_discrete = 2 / dt * math.asin(dt * omega_h / 2)
    modal = np.empty(steps + 1)
    errors = np.empty(steps + 1)
    history = np.empty((steps + 1, n)) if record else None

    def diagnose(index, field):
        modal[index] = float(field @ basis / basis_norm2)
        exact = initial * math.cos(omega_exact * time[index])
        errors[index] = math.sqrt(h * float((field - exact) @ (field - exact)))
        if history is not None:
            history[index] = field

    previous = initial.copy()
    current = previous + 0.5 * dt * dt * periodic_acceleration(previous, h, mu**2)
    diagnose(0, previous)
    diagnose(1, current)
    for index in range(1, steps):
        following = 2 * current - previous + dt * dt * periodic_acceleration(current, h, mu**2)
        previous, current = current, following
        diagnose(index + 1, current)
    return ModeRun(n, mode, h, dt, stability_number, omega_exact,
                   omega_discrete, x, time, modal, errors, current.copy(), initial,
                   field_history=history)


def estimate_frequency(time, values):
    """Estimate omega from the signal without receiving its theoretical frequency.

    The FFT selects a search interval. Least squares then minimizes the
    residual of a*cos(omega*t)+b*sin(omega*t)+d within that interval.
    """
    dt = float(time[1] - time[0])
    spectrum = np.abs(np.fft.rfft(values - np.mean(values)))
    frequencies = 2 * math.pi * np.fft.rfftfreq(len(values), dt)
    peak = int(np.argmax(spectrum[1:]) + 1)
    spacing = float(frequencies[1])
    center = float(frequencies[peak])
    lower = max(spacing * 0.1, center - spacing)
    upper = min(math.pi / dt * 0.99, center + spacing)

    def linear_fit(omega):
        design = np.column_stack((np.cos(omega * time), np.sin(omega * time),
                                  np.ones_like(time)))
        coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
        residual = values - design @ coefficients
        return float(residual @ residual), coefficients

    fit = minimize_scalar(lambda omega: linear_fit(omega)[0],
                          bounds=(lower, upper), method="bounded",
                          options={"xatol": 1e-13, "maxiter": 200})
    if not fit.success:
        raise RuntimeError("The frequency fit did not converge")
    cost, coefficients = linear_fit(float(fit.x))
    return {"omega_fit": float(fit.x), "fit_rms": math.sqrt(cost / len(values)),
            "fit_cos": float(coefficients[0]), "fit_sin": float(coefficients[1]),
            "fit_offset": float(coefficients[2]), "fft_omega": center,
            "fit_lower": lower, "fit_upper": upper}
