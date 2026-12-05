"""Validate the centered Klein-Gordon scheme on a periodic interval.

Use --animate for the computed field in a native Matplotlib window.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from flat_klein_gordon import (
    evolve_mode, estimate_frequency, periodic_acceleration, periodic_energy,
)

ROOT=Path(__file__).resolve().parent
if ROOT.name=='src':
    ROOT=ROOT.parent
OUT=ROOT/'results/flat'
CONFIG={'mu_hat':.7,'L_hat':2*math.pi,'A_hat':1.,'T_hat':20.,'safety':.8,
        'dispersion_N':256,'dispersion_modes':[1,2,3,4],
        'convergence_mode':2,'convergence_N':[64,128,256,512]}
BLUE='#214b74'
ORANGE='#b66b32'


def save_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def scientific(value, signed=False, digits=3):
    sign = '+' if signed else ''
    mantissa, exponent = format(value, f'{sign}.{digits}e').split('e')
    return rf'${mantissa}\times10^{{{int(exponent)}}}$'


def table(command, columns, headers, rows):
    lines = [rf'\newcommand{{\{command}}}{{%', rf'\begin{{tabular}}{{{columns}}}',
             r'\toprule', headers + r' \\', r'\midrule']
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}', '}'])


def plot_results(base,dispersion,convergence):
    """The three report figures use only the measured values of these runs."""
    def save(figure,name):
        figure.savefig(OUT/'figures'/f'{name}.pdf',bbox_inches='tight')
        plt.close(figure)

    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
        'font.size':12,'axes.labelsize':12,'legend.fontsize':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8696a4',
        'xtick.color':'#3c4b59','ytick.color':'#3c4b59','pdf.fonttype':42})
    figure,axes=plt.subplots(2,1,figsize=(6.3,4.5),sharex=True,layout='constrained',
                             gridspec_kw={'height_ratios':[1.5,1]})
    exact=np.cos(base.omega_exact*base.time)
    axes[0].plot(base.time,exact,color='#303030',lw=1,label='Solución exacta')
    stride=max(1,len(base.time)//100)
    axes[0].plot(base.time[::stride],base.modal[::stride],'o',ms=2.4,
                 color=BLUE,label='Cálculo numérico')
    for value in [-1,1]:axes[0].axhline(value,color='#a4afb8',lw=.7,ls='--',zorder=0)
    axes[0].set(ylabel=r'$a_2(\widehat t)$',ylim=(-1.2,1.2),xlim=(0,20))
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.25),ncol=2,frameon=False)
    axes[1].plot(base.time,base.modal-exact,color=BLUE,lw=1.2)
    axes[1].axhline(0,color='#bac3cb',lw=.6)
    axes[1].set(xlabel=r'Tiempo $\widehat t$',ylabel='Diferencia')
    save(figure,'evolution')

    figure,axes=plt.subplots(1,2,figsize=(6.3,3.1),layout='constrained')
    modes=np.array([row['j'] for row in dispersion])
    measured=np.array([row['omega_fit'] for row in dispersion])
    k2=np.linspace(0,float(max(modes)**2),100)
    axes[0].plot(k2,k2+CONFIG['mu_hat']**2,color='#303030',lw=1,label='Relación exacta')
    axes[0].plot(modes**2,measured**2,'o',color=BLUE,mfc='white',ms=5,label='Medición')
    axes[0].set(xlabel=r'$\widehat k_j^2$',ylabel=r'$\widehat\omega_j^2$')
    axes[0].legend(loc='upper left',frameon=False,fontsize=9)
    axes[1].axhline(0, color='#a4afb8', lw=.8)
    axes[1].plot(modes, [1e5 * row['frequency_relative_error'] for row in dispersion],
                 'o-', color=BLUE, lw=1.2, ms=4)
    axes[1].set(xlabel=r'Modo $j$', ylabel=r'Error relativo ($10^{-5}$)',
                xticks=modes, ylim=(-14, 2), yticks=[-12, -8, -4, 0])
    save(figure,'dispersion')

    figure,ax=plt.subplots(figsize=(5.8,3.6),layout='constrained')
    h=np.array([row['h_hat'] for row in convergence])
    error=np.array([row['l2_max'] for row in convergence])
    ax.loglog(h,error,'o-',color=BLUE,lw=1.3,ms=5,label='Error medido')
    ax.loglog(h,error[-1]*(h/h[-1])**2,'--',color='#747d86',lw=1,label=r'Referencia $h^2$')
    ax.set(xlabel=r'Paso espacial $h$',ylabel=r'Error máximo $L^2$')
    ax.set_xticks(h,[f'{value:.3f}' for value in h])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False,loc='upper left')
    save(figure,'convergence')


def check_variable_potential(n):
    """Evolve B(x) cos(t), where V = 1 + B''/B, through t = 20."""
    h = CONFIG['L_hat'] / n
    time_end = CONFIG['T_hat']
    x = h * np.arange(n)
    cosine = np.cos(x)
    initial = 1 + 0.2 * cosine
    potential = 1 - 0.2 * cosine / initial
    bound = 2 / math.sqrt(4 / h**2 + max(potential))
    steps = math.ceil(time_end / (CONFIG['safety'] * bound))
    dt = time_end / steps

    previous = initial
    current = previous + 0.5 * dt**2 * periodic_acceleration(previous, h, potential)
    energy_start = periodic_energy(previous, current, h, dt, potential)
    max_drift = 0.0
    max_error = 0.0
    for step in range(1, steps + 1):
        error = current - initial * math.cos(step * dt)
        max_error = max(max_error, math.sqrt(h * (error @ error)))
        energy = periodic_energy(previous, current, h, dt, potential)
        max_drift = max(max_drift, abs(energy / energy_start - 1))
        if step < steps:
            following = 2 * current - previous + dt**2 * periodic_acceleration(current, h, potential)
            previous, current = current, following
    return max_error, max_drift


def write_tables(cases, dispersion, convergence):
    tables = [table('flatRuns', 'lrrl', r'Ejecución & Puntos $N$ & Modo $j$ & Comprobación', [
        [rf'\texttt{{N{n}\_j{j}}}', str(n), str(j),
         'Dispersión y refinamiento' if (n, j) == (256, 2) else
         'Dispersión' if n == 256 else 'Refinamiento']
        for n, j in cases
    ])]
    dispersion_rows = []
    for row in dispersion:
        j, h, dt = row['j'], row['h_hat'], row['dt_hat']
        omega = row['omega_exact_hat']
        k = 2 * math.pi * j / CONFIG['L_hat']
        leading_error = h**2 * ((dt / h)**2 * omega**4 - k**4) / (24 * omega**2)
        discrete_error = row['omega_discrete_hat'] / omega - 1
        dispersion_rows.append([
            str(j), rf'\({omega:.8f}\)', rf"\({row['omega_fit']:.8f}\)",
            scientific(row['frequency_relative_error'], signed=True),
            scientific(discrete_error, signed=True), scientific(leading_error, signed=True),
        ])
    tables.append(table(
        'flatDispersion', 'rccccc',
        r'$j$ & $\omega$ & $\omega_{\rm med}$ & $\varepsilon_{\rm med}$ & $\varepsilon_h$ & $\varepsilon_2$',
        dispersion_rows,
    ))
    tables.append(table(
        'flatConvergence', 'rccc', r'$N$ & Paso temporal & Error máximo & Orden observado',
        [[str(row['N']), f"{row['dt_hat']:.6f}", scientific(row['l2_max']),
          '---' if row['observed_order'] is None else f"{row['observed_order']:.4f}"]
         for row in convergence],
    ))

    baseline = next(row for row in dispersion if row['j'] == 2)
    tuning = [['$0.80$', rf"\({baseline['dt_hat'] / baseline['h_hat']:.6f}\)",
               scientific(baseline['frequency_relative_error'], signed=True), scientific(baseline['l2_max'])]]
    for safety in (0.8909, 0.95):
        run = evolve_mode(256, 2, safety=safety)
        frequency = estimate_frequency(run.time, run.modal)['omega_fit']
        tuning.append([rf'\({safety:g}\)', rf'\({run.dt / run.h:.6f}\)',
                       scientific(frequency / run.omega_exact - 1, signed=True),
                       scientific(max(run.l2_error))])
    tables.append(table(
        'flatTuning', 'rccc', r'Factor & $\lambda=\Delta t/h$ & Error de frecuencia & Error máximo', tuning,
    ))

    variable = [(n, *check_variable_potential(n)) for n in (128, 256)]
    tables.append(table(
        'flatVariable', 'rcc', r'$N$ & Error máximo $L^2$ & Variación relativa de $\mathcal E$',
        [[str(n), scientific(error), scientific(drift)] for n, error, drift in variable],
    ))
    print(f'Variable periodic potential: error ratio {variable[0][1] / variable[1][1]:.3f}, '
          f'maximum energy drift {max(row[2] for row in variable):.2e}')
    (OUT / 'tables.tex').write_text('\n\n'.join(tables) + '\n', encoding='utf-8')


def run_study():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'traces').mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
    cases=sorted(set([(CONFIG['dispersion_N'],j) for j in CONFIG['dispersion_modes']]
                    +[(n,CONFIG['convergence_mode']) for n in CONFIG['convergence_N']]))
    rows={};base=None
    for n,j in cases:
        run=evolve_mode(n,j,mu=CONFIG['mu_hat'],length=CONFIG['L_hat'],
            amplitude=CONFIG['A_hat'],final_time=CONFIG['T_hat'],safety=CONFIG['safety'],
            record=(n,j)==(256,2))
        fit=estimate_frequency(run.time,run.modal)
        recurrence_error=float(np.max(abs(run.modal-np.cos(run.omega_discrete*run.time))))
        frequency_error=abs(fit['omega_fit']-run.omega_discrete)
        if recurrence_error>1e-9 or frequency_error>1e-6:
            raise ArithmeticError(f'The discrete mode check failed for N={n}, j={j}.')
        rows[n,j]={'N':n,'j':j,'h_hat':run.h,'dt_hat':run.dt,'steps':len(run.time)-1,
            'stability_number':run.stability_number,'omega_exact_hat':run.omega_exact,
            'omega_discrete_hat':run.omega_discrete,**fit,
            'frequency_relative_error':fit['omega_fit']/run.omega_exact-1,
            'fit_discrete_difference':frequency_error,'modal_recurrence_error':recurrence_error,
            'l2_final':float(run.l2_error[-1]),'l2_max':float(max(run.l2_error))}
        np.savetxt(OUT/'traces'/f'N{n}_j{j}.csv',
            np.column_stack((run.time,run.modal,np.cos(run.omega_exact*run.time),run.l2_error)),
            delimiter=',',header='t_hat,a_numeric,a_exact,l2_error',comments='')
        if (n,j)==(256,2):base=run
    dispersion=[rows[CONFIG['dispersion_N'],j] for j in CONFIG['dispersion_modes']]
    convergence=[dict(rows[n,CONFIG['convergence_mode']]) for n in CONFIG['convergence_N']]
    for i,row in enumerate(convergence):
        row['observed_order']=None if i==0 else math.log(convergence[i-1]['l2_max']/row['l2_max'],2)
    if not all(1.9<row['observed_order']<2.1 for row in convergence[1:]):
        raise ArithmeticError('The chosen refinement does not show the expected second order.')
    save_csv('dispersion.csv',dispersion);save_csv('convergence.csv',convergence)
    write_tables(cases, dispersion, convergence)
    plot_results(base,dispersion,convergence)
    print('7 flat evolutions completed. Observed refinement orders:',
          ', '.join(f"{row['observed_order']:.6f}" for row in convergence[1:]))
    return base


def field_figure(run):
    """Plot actual recorded finite-difference fields, not a modal reconstruction."""
    figure,(space,probe)=plt.subplots(2,1,figsize=(8,6))
    figure.subplots_adjust(left=.12,right=.97,top=.88,bottom=.22,hspace=.5)
    figure.suptitle('Flat Klein-Gordon: μ = 0.7, N = 256, j = 2',fontsize=16)
    x=np.r_[run.x,CONFIG['L_hat']]
    close=lambda field:np.r_[field,field[0]]
    space.plot(x,close(run.initial_field),'--',color='#b1bcc6',lw=1,label='Initial field')
    field_line,=space.plot(x,close(run.field_history[0]),color=BLUE,lw=2,label='Computed field')
    ends,=space.plot([0,x[-1]],[1,1],'o',color=ORANGE,ms=4)
    space.set(xlim=(0,x[-1]),ylim=(-1.2,1.2),xlabel=r'$\widehat x$',ylabel=r'$\widehat\Phi$')
    space.set_xticks([0,math.pi,2*math.pi],['0',r'$\pi$',r'$2\pi$'])
    space.set_title('Periodic ends: 0 and 2π identify the same point',fontsize=11)
    space.legend(loc='upper right',fontsize=9,frameon=False)
    values=run.field_history[:,0]
    probe.plot(run.time,values,color=BLUE,lw=1.2)
    for value in [-1,1]:probe.axhline(value,color='#9eabb7',ls='--',lw=.8)
    cursor=probe.axvline(0,color=ORANGE,lw=1)
    point,=probe.plot([0],[values[0]],'o',color=ORANGE,ms=4)
    probe.set(xlim=(0,run.time[-1]),ylim=(-1.2,1.2),xlabel=r'$\widehat t$',ylabel=r'$\widehat\Phi(0,\widehat t)$')
    probe.set_title('Field at x = 0; dashed lines mark the constant envelope',fontsize=11)
    clock=figure.text(.97,.915,'',ha='right',fontsize=11,color=BLUE)
    def draw(index):
        field_line.set_ydata(close(run.field_history[index]));ends.set_ydata([values[index]]*2)
        cursor.set_xdata([run.time[index]]*2);point.set_data([run.time[index]],[values[index]])
        clock.set_text(f'Time = {run.time[index]:.2f}')
        return field_line,ends,cursor,point,clock
    draw(0)
    return figure,draw


def show_animation(run):
    from matplotlib.widgets import Slider,Button
    plt.switch_backend('TkAgg')
    figure,draw=field_figure(run)
    figure.canvas.manager.set_window_title('Flat Klein-Gordon - periodic validation')
    slider=Slider(figure.add_axes([.15,.105,.78,.035]),'Time',0,run.time[-1],valinit=0,valstep=run.dt)
    button=Button(figure.add_axes([.15,.025,.16,.05]),'Pause')
    state={'index':0,'playing':True}
    stride=max(1,round(2/(30*run.dt)))
    def display():
        draw(state['index']);slider.eventson=False
        slider.set_val(run.time[state['index']]);slider.eventson=True
        button.label.set_text('Pause' if state['playing'] else 'Play')
        figure.canvas.draw_idle()
    def advance():
        if state['playing']:
            state['index']=min(state['index']+stride,len(run.time)-1)
            if state['index']==len(run.time)-1:state['playing']=False
            display()
    def toggle(_):
        if state['index']==len(run.time)-1:state['index']=0
        state['playing']=not state['playing'];display()
    def seek(value):
        state['index']=int(round(value/run.dt));state['playing']=False;display()
    slider.on_changed(seek);button.on_clicked(toggle)
    figure.canvas.mpl_connect('key_press_event',lambda event:toggle(event) if event.key==' ' else None)
    timer=figure.canvas.new_timer(interval=33);timer.add_callback(advance);timer.start()
    plt.show();timer.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--animate',action='store_true',help='Open the existing 1D field in Python')
    args=parser.parse_args()
    base=run_study()
    if args.animate:show_animation(base)


if __name__=='__main__':
    main()
