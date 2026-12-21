from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

FS = 200_000
FC_SIM = 25_000
FM = 1_000
M_MOD = 0.5
DURACION = 0.005

def demodular_envolvente(senal, fs, fc_lp=4000.0):
    env = np.abs(senal)
    env_ac = env - np.mean(env)
    b, a = butter(4, fc_lp / (0.5 * fs), btype='low')
    rec = filtfilt(b, a, env_ac)
    pico = np.max(np.abs(rec))
    return rec / pico if pico > 0 else rec

def main():
    out_path = Path(__file__).resolve().parent.parent / 'results' / 'simulacion_am_433mhz.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(0, DURACION, 1.0 / FS)
    moduladora = np.cos(2.0 * np.pi * FM * t)
    envolvente = 1.0 + M_MOD * moduladora
    am_bb = envolvente * np.exp(1j * 2.0 * np.pi * FC_SIM * t)
    ventana = np.hanning(len(am_bb))
    freqs_khz = np.fft.fftshift(np.fft.fftfreq(len(am_bb), d=1.0 / FS)) / 1e3
    fft_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(am_bb * ventana))) / len(am_bb), 1e-12))
    demod = demodular_envolvente(am_bb, FS, fc_lp=4000.0)
    mask_t = (t * 1e3) <= 3.0
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    axes[0].plot(t[mask_t] * 1e3, np.real(am_bb[mask_t]), label='I (In-phase)', linewidth=0.9)
    axes[0].plot(t[mask_t] * 1e3, np.imag(am_bb[mask_t]), label='Q (Quadrature)', linewidth=0.9, alpha=0.8)
    axes[0].set_title('Simulacion AM: I y Q (Ref 433 MHz, fm=1 kHz, m=0.5)')
    axes[0].set_xlabel('Tiempo (ms)')
    axes[0].set_ylabel('Amplitud')
    axes[0].set_xlim(0, 3.0)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(freqs_khz, fft_db, color='#2ca02c', linewidth=0.9)
    axes[1].set_title('Simulacion AM: Espectro FFT')
    axes[1].set_xlabel('Frecuencia (kHz)')
    axes[1].set_ylabel('Magnitud relativa (dB)')
    axes[1].set_xlim(-60, 60)
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(t[mask_t] * 1e3, demod[mask_t], color='#9467bd', label='Demodulada', linewidth=1.1)
    axes[2].plot(t[mask_t] * 1e3, moduladora[mask_t], '--', color='black', alpha=0.65, label='Original 1 kHz', linewidth=0.9)
    axes[2].set_title('Simulacion AM: Demodulada vs Original')
    axes[2].set_xlabel('Tiempo (ms)')
    axes[2].set_ylabel('Amplitud normalizada')
    axes[2].set_xlim(0, 3.0)
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print('Guardado:', out_path)

if __name__ == '__main__':
    main()
