import numpy as np
import matplotlib.pyplot as plt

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
plt.show()