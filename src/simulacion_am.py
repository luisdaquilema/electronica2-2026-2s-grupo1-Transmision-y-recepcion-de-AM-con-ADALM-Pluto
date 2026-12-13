import os
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt

FC_PROYECTO = 433e6
FM = 1e3
M_MOD = 0.5
FC_SIM = 25e3
FS = 400e3
DURACION = 3e-3

t = np.arange(0, DURACION, 1 / FS)
mensaje = np.cos(2 * np.pi * FM * t)
ac = 1.0
envolvente = ac * (1.0 + M_MOD * mensaje)
senal_am = envolvente * np.cos(2 * np.pi * FC_SIM * t)

rectificada = np.abs(senal_am)
b, a = butter(4, 3e3 / (FS / 2), btype="low")
recuperada_cruda = filtfilt(b, a, rectificada)
recuperada = recuperada_cruda - np.mean(recuperada_cruda)
if np.max(np.abs(recuperada)) > 0:
    recuperada = recuperada / np.max(np.abs(recuperada))

# Estimacion numerica del indice de modulacion en la envolvente ideal
env_max = np.max(envolvente)
env_min = np.min(envolvente)
m_medido = (env_max - env_min) / (env_max + env_min)
bw_teorico_khz = (2 * FM) / 1e3
print(f"Referencia RF: {FC_PROYECTO/1e6:.0f} MHz | fm: {FM/1e3:.1f} kHz | m teorico: {M_MOD:.2f} | m medido: {m_medido:.2f} | BW AM: {bw_teorico_khz:.1f} kHz")

n = len(senal_am)
freqs = np.fft.rfftfreq(n, d=1 / FS) / 1e3
espectro_db = 20 * np.log10(np.abs(np.fft.rfft(senal_am)) / (n / 2) + 1e-12)

fig, axs = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)

axs[0].plot(t * 1e3, senal_am, color="#1f77b4", linewidth=0.8, label="Senal AM s(t)")
axs[0].plot(t * 1e3, envolvente, "--", color="#d62728", linewidth=1.2, label="Envolvente (m = 0.5)")
axs[0].plot(t * 1e3, -envolvente, "--", color="#d62728", linewidth=1.2)
axs[0].set_title("Simulacion AM ^(Ref RF: 433 MHz | fm = 1 kHz | m = 0.5^)")
axs[0].set_xlabel("Tiempo ^(ms^)")
axs[0].set_ylabel("Amplitud")
axs[0].set_xlim(0, 2.0)
axs[0].grid(True, alpha=0.3)
axs[0].legend(loc="upper right")

axs[1].plot(freqs, espectro_db, color="#2ca02c", linewidth=1.0)
axs[1].set_title("Espectro de magnitud ^(FFT^) de la senal AM simulada")
axs[1].set_xlabel("Frecuencia ^(kHz^)")
axs[1].set_ylabel("Magnitud ^(dB^)")
axs[1].set_xlim(0, 60)
axs[1].set_ylim(-80, 5)
axs[1].grid(True, alpha=0.3)

axs[2].plot(t * 1e3, mensaje, "--", color="#7f7f7f", linewidth=1.1, label="Tono original 1 kHz")
axs[2].plot(t * 1e3, recuperada, color="#9467bd", linewidth=1.3, label="Senal demodulada")
axs[2].set_title("Comparacion de senal moduladora y senal demodulada")
axs[2].set_xlabel("Tiempo ^(ms^)")
axs[2].set_ylabel("Amplitud normalizada")
axs[2].set_xlim(0, 3.0)
axs[2].grid(True, alpha=0.3)
axs[2].legend(loc="upper right")

ruta_salida = os.path.join("..", "results", "simulacion_am_433mhz.png")
plt.savefig(ruta_salida, dpi=150)
plt.show()
