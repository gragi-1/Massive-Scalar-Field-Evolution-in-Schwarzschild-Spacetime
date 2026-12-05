"""Evolve the l=1 massive scalar field on a fixed Schwarzschild background."""

from dataclasses import dataclass
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import wrightomega

from run_flat_validation import BLUE, ORANGE, plt, scientific, table


ROOT = Path(__file__).resolve().parent
if ROOT.name == 'src':
    ROOT = ROOT.parent
OUT = ROOT / 'results' / 'schwarzschild'

ELL = 1
PRINCIPAL = ELL + 1
INNER = -26.0
SPACE_STEP = 0.1
STEP_RATIO = 0.8
EARLY = (8, 58)
REFLECTION_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Case:
    alpha: float
    probe: int
    outer: int
    reference_outer: int
    diagnostic_end: int
    late: tuple[int, int]
    alternate: tuple[int, int]


CASES = (
    Case(alpha=0.40, probe=34, outer=400, reference_outer=520, diagnostic_end=960,
         late=(295, 675), alternate=(370, 690)),
    Case(alpha=0.30, probe=60, outer=3000, reference_outer=3400, diagnostic_end=7350,
         late=(1000, 5500), alternate=(1600, 5600)),
    Case(alpha=0.45, probe=22, outer=400, reference_outer=520, diagnostic_end=960,
         late=(135, 465), alternate=(185, 495)),
)


@dataclass(frozen=True)
class Fit:
    omega_real: float
    omega_imag: float
    residual: float
    coefficients: np.ndarray
    origin: float


def radius_and_potential(x, alpha):
    """Invert x = r/M + 2 log(r/(2M) - 1) and evaluate M^2 V."""
    offset = wrightomega(x / 2 - 1)
    radius = 2 * (1 + offset)
    redshift = offset / (1 + offset)
    potential = redshift * (alpha**2 + ELL * (ELL + 1) / radius**2 + 2 / radius**3)
    return radius, potential


def smooth_step(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15*x + 6*x**2)


def initial_field(x, radius, alpha):
    """Nodeless Coulomb profile, smoothly taken to zero before the edges."""
    peak_radius = PRINCIPAL**2 / alpha**2
    profile = (radius / peak_radius)**(ELL + 1)
    profile *= np.exp(-alpha**2 / PRINCIPAL * (radius - peak_radius))
    return profile * smooth_step((x + 22) / 14) * smooth_step((260 - x) / 80)


def radial_energy(previous, current, h, dt, potential):
    """Discrete energy with half weight at the left node and zero at the right."""
    velocity = (current - previous) / dt
    kinetic = velocity @ velocity - 0.5 * velocity[0]**2
    mass = (potential * current) @ previous - 0.5 * potential[0] * current[0] * previous[0]
    gradient = np.diff(current) @ np.diff(previous)
    return h * (kinetic + mass) + gradient / h


def evolve(alpha, *, end, outer, probe, h=SPACE_STEP):
    """Return probe samples, fractional horizon loss and final energy balance error."""
    x = INNER + h * np.arange(round((outer - INNER) / h) + 1)
    radius, potential = radius_and_potential(x, alpha)
    dt = STEP_RATIO * h
    if dt**2 * (4 / h**2 + max(potential)) >= 4:
        raise ValueError('The step violates the stability bound.')
    time = dt * np.arange(round(end / dt) + 1)
    probe_index = round((probe - INNER) / h)
    ratio2 = STEP_RATIO**2
    center = 2 - 2*ratio2 - dt**2 * potential

    previous = initial_field(x, radius, alpha)
    current = np.zeros_like(previous)
    current[1:-1] = previous[1:-1] + 0.5 * (
        ratio2 * (previous[:-2] - 2*previous[1:-1] + previous[2:])
        - dt**2 * potential[1:-1] * previous[1:-1]
    )
    initial_energy = radial_energy(previous, current, h, dt, potential)
    following = np.zeros_like(previous)
    signal = np.empty_like(time)
    absorbed = np.zeros_like(time)
    signal[:2] = previous[probe_index], current[probe_index]
    for level in range(1, len(time) - 1):
        following[1:-1] = (
            ratio2 * (current[:-2] + current[2:]) + center[1:-1] * current[1:-1]
            - previous[1:-1]
        )
        # Centered ingoing characteristic: psi_t - psi_x = 0 at the left.
        following[0] = (
            center[0] * current[0] + 2*ratio2 * current[1] - (1 - STEP_RATIO) * previous[0]
        ) / (1 + STEP_RATIO)
        # The right value is held at zero. Track the energy leaving through the left.
        velocity = (following[0] - previous[0]) / (2 * dt)
        absorbed[level + 1] = absorbed[level] + 2 * dt * velocity**2
        signal[level + 1] = following[probe_index]
        previous, current, following = current, following, previous
    final_energy = radial_energy(previous, current, h, dt, potential)
    imbalance = abs((final_energy + absorbed[-1]) / initial_energy - 1)
    return time, signal, absorbed / initial_energy, imbalance


def fit_damped(time, signal, window):
    """Fit (a cos(w*t) + b sin(w*t)) exp(g*t), allowing either sign of g."""
    dt = time[1] - time[0]
    i0 = np.searchsorted(time, window[0] - 1e-10)
    i1 = np.searchsorted(time, window[1] + 1e-10)
    stride = max(1, round(0.4 / dt))
    t = time[i0:i1:stride] - time[i0]
    values = signal[i0:i1:stride]
    length = t[-1]
    scaled_time = t / length

    # The starting frequency comes from the trace, separately in each window.
    fft_size = 1 << (16 * len(values) - 1).bit_length()
    spectrum = np.abs(np.fft.rfft((values - values.mean()) * np.hanning(len(values)), n=fft_size))
    frequencies = 2 * np.pi * np.fft.rfftfreq(fft_size, dt * stride)
    guess = frequencies[np.argmax(spectrum[1:]) + 1] * length

    def design(phase, log_gain):
        angle = phase * scaled_time
        envelope = np.exp(log_gain * scaled_time)
        return envelope[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))

    def residual(parameters):
        basis = design(*parameters)
        coefficients = np.linalg.lstsq(basis, values, rcond=None)[0]
        return basis @ coefficients - values

    bounds = ([max(0.01, guess - 2*np.pi), -12], [guess + 2*np.pi, 4])
    fit = least_squares(residual, [guess, 0], bounds=bounds, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise ArithmeticError('The damped-cosine fit did not converge.')
    basis = design(*fit.x)
    coefficients = np.linalg.lstsq(basis, values, rcond=None)[0]
    error = np.linalg.norm(fit.fun) / np.linalg.norm(values)
    return Fit(fit.x[0] / length, fit.x[1] / length, error, coefficients, time[i0])


def measure(case):
    time, signal, absorbed, balance = evolve(
        case.alpha, end=case.diagnostic_end, outer=case.outer, probe=case.probe,
    )
    _, reference, _, _ = evolve(
        case.alpha, end=case.diagnostic_end, outer=case.reference_outer, probe=case.probe,
    )
    difference = np.abs(signal - reference) / np.max(np.abs(reference))
    changed = np.flatnonzero(difference > REFLECTION_TOLERANCE)
    if not len(changed):
        raise ArithmeticError('Extend the comparison until the exterior reflection is detected.')
    reflection = time[changed[0]]
    if reflection <= max(case.late[1], case.alternate[1]):
        raise ArithmeticError('Use a late fit window before the exterior reflection.')

    early = fit_damped(time, signal, EARLY)
    late = fit_damped(time, signal, case.late)
    alternate = fit_damped(time, signal, case.alternate)
    coarse_time, coarse_signal, _, _ = evolve(
        case.alpha, end=case.late[1], outer=case.outer, probe=case.probe, h=2*SPACE_STEP,
    )
    coarse = fit_damped(coarse_time, coarse_signal, case.late)
    if max(late.omega_imag, alternate.omega_imag, coarse.omega_imag) >= 0:
        raise ArithmeticError('The sign of the late damping is not resolved.')

    comparison = math.sqrt(1 - case.alpha**2 / PRINCIPAL**2)
    freq_change = abs(late.omega_real - coarse.omega_real) / case.alpha
    rate_change = abs(late.omega_imag - alternate.omega_imag)
    print(f'alpha={case.alpha:.2f}  omega_R/mu={late.omega_real / case.alpha:.7f} '
          f'(Coulomb: {comparison:.7f})  M omega_I={late.omega_imag:+.3e}', flush=True)
    print(f'  reflection at t/M={reflection:.2f}; relative residual {late.residual:.2e}; '
          f'window change in rate {rate_change:.2e}; grid change in omega_R/mu '
          f'{freq_change:.2e}; energy balance error {balance:.1e}', flush=True)
    print(f'  short window: omega_R/mu={early.omega_real / case.alpha:.6f}, '
          f'M omega_I={early.omega_imag:+.3e}', flush=True)
    return {
        'case': case, 'time': time, 'signal': signal, 'absorbed': absorbed,
        'early': early, 'late': late, 'reflection': reflection,
        'coulomb': comparison, 'freq_change': freq_change, 'rate_change': rate_change,
        'balance': balance,
    }


def write_results(measurements):
    freqs, windows = [], []
    with (OUT / 'signals.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['alpha', 'time_over_M', 'psi_at_probe', 'energy_fraction_absorbed'])
        for result in measurements:
            case = result['case']
            late = result['late']
            freqs.append([
                rf'\({case.alpha:.2f}\)', rf'\({late.omega_real / case.alpha:.5f}\)',
                rf"\({result['coulomb']:.5f}\)", scientific(late.omega_imag, digits=1),
                scientific(result['rate_change'], digits=1),
            ])
            windows.append([
                rf'\({case.alpha:.2f}\)', str(case.probe), f'{case.outer} / {case.reference_outer}',
                f'{case.late[0]}--{case.late[1]}', f'{case.alternate[0]}--{case.alternate[1]}',
                rf"\({result['reflection']:.1f}\)",
            ])
            time = result['time']
            stride = round(0.4 / (time[1] - time[0]))
            last = np.searchsorted(time, max(case.late[1], case.alternate[1]) + 1e-10, side='right')
            writer.writerows(
                (case.alpha, f'{t:.2f}', f'{value:.12g}', f'{loss:.12g}')
                for t, value, loss in zip(time[:last:stride], result['signal'][:last:stride],
                                          result['absorbed'][:last:stride])
            )
    tables = [
        table('radialFrequencies', 'rcccc',
              r'$\alpha$ & $(\omega_R/\mu)_{\rm med}$ & $\sqrt{1-\alpha^2/4}$ & $M\omega_I$ & Cambio de $M\omega_I$',
              freqs),
        table('radialWindows', 'rccccc',
              r'$\alpha$ & $x_{\rm obs}$ & $x_R$ / ampliado & Ajuste & Contraste & Reflexión',
              windows),
    ]
    (OUT / 'tables.tex').write_text('\n\n'.join(tables) + '\n', encoding='utf-8')


def plot_radial(result):
    case = result['case']
    fit = result['late']
    time, signal = result['time'], result['signal']
    fig, (potential_ax, short_ax, long_ax) = plt.subplots(
        3, 1, figsize=(6.3, 5.9), layout='constrained',
        gridspec_kw={'height_ratios': [1.1, 1, 1.1]},
    )
    x = np.linspace(INNER, 90, 900)
    _, potential = radius_and_potential(x, case.alpha)
    potential_ax.plot(x, potential, color=BLUE, lw=1.5, label=r'Potencial $M^2 V_1$')
    potential_ax.axhline(case.alpha**2, color='#687584', ls='--', lw=1, label=r'Umbral $\alpha^2$')
    potential_ax.axhline(fit.omega_real**2, color=ORANGE, ls=':', lw=1.4,
                         label=r'Frecuencia medida $(M\omega_R)^2$')
    potential_ax.axvline(case.probe, color='#a4afb8', lw=.8)
    potential_ax.text(case.probe + 2, .06, 'Sonda', color='#4c5965', fontsize=10)
    well = np.flatnonzero((potential[1:-1] < potential[:-2]) &
                          (potential[1:-1] < potential[2:]))[0] + 1
    potential_ax.annotate('Pozo', xy=(x[well], potential[well]), xytext=(x[well] + 6, .096),
                          color='#4c5965', fontsize=10,
                          arrowprops={'arrowstyle': '->', 'color': '#687584', 'lw': .8})
    potential_ax.set(xlim=(INNER, 90), ylabel=r'$M^2 V_1$', xlabel=r'Coordenada radial $r_*/M$')
    potential_ax.legend(loc='lower right', frameon=False, ncol=1)

    early = time <= 65
    short_ax.axvspan(*EARLY, color='#d9e3ed', alpha=.65)
    short_ax.plot(time[early], signal[early], color=BLUE, lw=1.15)
    short_ax.set(xlim=(0, 65), ylabel=r'$\psi(t,r_{*,\mathrm{obs}})$',
                 xlabel=r'Tiempo $t/M$', title='Respuesta inicial')

    late = (time >= case.late[0]) & (time <= case.late[1])
    t = time[late]
    envelope = np.linalg.norm(fit.coefficients) * np.exp(fit.omega_imag * (t - fit.origin))
    long_ax.plot(t, signal[late], color=BLUE, lw=.95, label='Señal calculada')
    long_ax.plot(t, envelope, color=ORANGE, ls='--', lw=1.35, label='Envolvente ajustada')
    long_ax.plot(t, -envelope, color=ORANGE, ls='--', lw=1.35)
    long_ax.set(xlim=case.late, ylabel=r'$\psi(t,r_{*,\mathrm{obs}})$',
                xlabel=r'Tiempo $t/M$')
    long_ax.set_title('Oscilación tardía', loc='left', pad=7)
    long_ax.legend(loc='lower right', bbox_to_anchor=(1, 1.025), ncol=2,
                   frameon=False, borderaxespad=0)
    fig.savefig(OUT / 'field.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_rotation(measurements):
    """Threshold for m=1 estimated from the measured Schwarzschild frequencies."""
    alpha = np.array([result['case'].alpha for result in measurements])
    omega = np.array([result['late'].omega_real for result in measurements])
    levels = np.linspace(alpha[0], alpha[-1], 200)
    measured = np.interp(levels, alpha, omega)
    limit = 4*measured / (1 + 4*measured**2)
    threshold_points = 4*omega / (1 + 4*omega**2)

    fig, ax = plt.subplots(figsize=(5.4, 3.25), layout='constrained')
    ax.fill_betweenx(levels, limit, 1, color='#dbe8f2', label=r'$m\Omega_H>\omega_R$')
    ax.plot(limit, levels, color=BLUE, lw=1.5, label='Umbral estimado')
    ax.plot(threshold_points, alpha, 'o', color=BLUE, ms=4, label='Frecuencias medidas')
    ax.set(xlabel=r'Espín $\chi$', ylabel=r'Acoplamiento $\alpha$',
           xlim=(.83, 1.005), ylim=(.295, .455), yticks=alpha)
    ax.legend(loc='upper left', frameon=False)
    fig.savefig(OUT / 'rotation.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    measurements = sorted((measure(case) for case in CASES), key=lambda row: row['case'].alpha)
    write_results(measurements)
    with plt.rc_context({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                         'font.size': 11, 'legend.fontsize': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42}):
        plot_radial(next(row for row in measurements if row['case'].alpha == 0.4))
        plot_rotation(measurements)


if __name__ == '__main__':
    main()
