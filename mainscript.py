import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as fft

# 1. Астрофизические параметры пульсара в Крабовидной туманности (PSR B0531+21)
P0 = 0.0334                  # период вращения, с
nu0 = 1.0 / P0               # частота вращения, Гц
nu_dot = -3.77e-10           # производная частоты (замедление), Гц/с

# 2. Параметры временной сетки и наблюдения
T_obs = 20.0                 # длительность наблюдения, с
dt = 1e-4                    # шаг сетки времени, с (0.1 мс)

# 3. Параметры профиля в темпах счета [отсчетов/с]
R_bg = 600.0                 # постоянный фон (туманность + фон неба)

A_mp = 5400.0                # амплитуда главного импульса (MP)
phi_mp = 0.25                # фаза максимума MP
w50_mp = 0.04                # ширина MP на полувысоте (в долях периода)

A_ip = 0.35 * A_mp           # амплитуда интеримпульса (IP)
phi_ip = 0.65                # фаза максимума IP
w50_ip = 0.06                # ширина IP на полувысоте (в долях периода)

def get_phase(t):
    return (nu0 * t + 0.5 * nu_dot * t**2) % 1.0

def get_rate_true(phi):
    sigma_mp = w50_mp / (2 * np.sqrt(2 * np.log(2)))
    sigma_ip = w50_ip / (2 * np.sqrt(2 * np.log(2)))

    deltaphi_mp = ((phi - phi_mp + 0.5) % 1.0) - 0.5
    deltaphi_ip = ((phi - phi_ip + 0.5) % 1.0) - 0.5

    gauss_mp = A_mp * np.exp(-0.5 * (deltaphi_mp / sigma_mp)**2)
    gauss_ip = A_ip * np.exp(-0.5 * (deltaphi_ip / sigma_ip)**2)

    return R_bg + gauss_mp + gauss_ip


phi_grid = np.linspace(0, 1, 100000)
R_true_phi = get_rate_true(phi_grid)

t_grid = np.arange(0, T_obs, dt)
R_true_t = get_rate_true(get_phase(t_grid))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))

ax1.plot(phi_grid, R_true_phi, color='navy')
ax1.set_title("Эталонный профиль пульсара Краба по фазе")
ax1.set_xlabel("Фаза вращения $\\phi$")
ax1.set_ylabel("Темп счета, отсч/с")
ax1.grid(True, alpha=0.3)

mask = t_grid <= 0.1
ax2.plot(t_grid[mask] * 1000, R_true_t[mask], color='darkgreen')
ax2.set_title("Идеальный сигнал во времени (первые 100 мс)")
ax2.set_xlabel("Время, мс")
ax2.set_ylabel("Темп счета, отсч/с")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ideal_plt.png", dpi=300, bbox_inches="tight")
plt.show()



N = len(t_grid)
C = fft.rfft(R_true_t)
freqs = np.fft.rfftfreq(len(t_grid), d=dt)
amp = 2 * np.abs(C) / N

def synthesis_fourier(C, freqs, M, n_samples):
    C_filtered = C.copy()
    C_filtered[freqs > (M + 0.5)*nu0] = 0.0
    return np.fft.irfft(C_filtered, n=n_samples)

R_fourier_5 = synthesis_fourier(C, freqs, M=5, n_samples=N)
R_fourier_30 = synthesis_fourier(C, freqs, M=30, n_samples=N)


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

freq_mask = freqs <= 1000
ax1.plot(freqs[freq_mask], amp[freq_mask], color='darkblue', linewidth=1.2)
ax1.set_title("Амплитудный спектр идеального сигнала (гармоники частоты $\\nu_0 \\approx 29.94$ Гц)")
ax1.set_xlabel("Частота, Гц")
ax1.set_ylabel("Амплитуда гармоники, отсч/с")
ax1.grid(True, alpha=0.3)

t_mask = t_grid <= 0.05
ax2.plot(t_grid[t_mask] * 1000, R_true_t[t_mask],
         label="Исходный профиль $R_{\\text{true}}(t)$", color='black', linewidth=2)
ax2.plot(t_grid[t_mask] * 1000, R_fourier_5[t_mask],
         label="Фурье-синтез ($M = 5$ гармоник)", color='crimson', linestyle='--', linewidth=1.5)
ax2.plot(t_grid[t_mask] * 1000, R_fourier_30[t_mask],
         label="Фурье-синтез ($M = 30$ гармоник)", color='limegreen', linestyle=':', linewidth=2.2)

ax2.set_title("Сравнение исходного сигнала и Фурье-синтеза (первые 50 мс)")
ax2.set_xlabel("Время, мс")
ax2.set_ylabel("Темп счета, отсч/с")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fourier_plt.png", dpi=300, bbox_inches="tight")
plt.show()


R_max = np.max(R_fourier_30) * 1.01
N_est = int(1.2 * R_max * T_obs) 
dt_cand = np.random.exponential(scale=1.0 / R_max, size=N_est)
t_cand = np.cumsum(dt_cand)
t_cand = t_cand[t_cand < T_obs]
R_at_cand = np.interp(t_cand, t_grid, R_fourier_30) #высота R_t в момент прилета кандидата
u = np.random.uniform(0.0, 1.0, size=len(t_cand))
t_photons = t_cand[u <= (R_at_cand / R_max)]

#print(len(t_photons))

deadtime = 0.0001
def apply_dead_time(t_photons, tau_d, paralyzable=False):
    t_photons_filt = [t_photons[0]]
    for x in t_photons[1::]:
        if x - t_photons_filt[-1] >= tau_d:
            t_photons_filt += [x]
        else:
            continue
    return np.array(t_photons_filt)

'''print(len(t_photons))
print (len(apply_dead_time(t_photons, deadtime)))'''

t_photons_filt = apply_dead_time(t_photons, deadtime)


def epoch_folding(t_photons_filt, k, T_obs):
    phases = get_phase(t_photons_filt)
    counts, bin_edges = np.histogram(phases, bins=k, range=(0.0, 1.0))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    t_exp_bin = T_obs / k
    rate_obs = counts / t_exp_bin
    rate_err = np.sqrt(counts) / t_exp_bin
    return bin_centers, rate_obs, rate_err

bin_centers, rate_obs, rate_err = epoch_folding(t_photons_filt, k=100, T_obs=T_obs)
R_theory_phi = R_true_phi / (1.0 + R_true_phi * deadtime)

plt.figure(figsize=(10, 5))
plt.plot(phi_grid, R_true_phi, label="Идеальный профиль $R_{\\text{true}}(\\phi)$", color="black", linestyle="--")
plt.plot(phi_grid, R_theory_phi, label="Теория Кнолла $R_{\\text{true}} / (1 + R_{\\text{true}}\\tau_d)$", color="crimson", linewidth=2)
plt.errorbar(bin_centers, rate_obs, yerr=rate_err, fmt="o", markersize=4, color="navy", alpha=0.8, label="Симуляция + Epoch Folding ($k=100$)")

plt.title(f"Искажение профиля пульсара Краба мертвым временем $\\tau_d = {deadtime*1e6:.0f}$ мкс")
plt.xlabel("Фаза вращения $\\phi$")
plt.ylabel("Темп счета, отсч/с")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("mk_random_plot.png", dpi=300, bbox_inches="tight")
plt.show()
        

