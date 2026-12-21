from pathlib import Path
import adi
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

URI_PLUTO = 'ip:192.168.2.1'
FC_RF = 433e6
FM = 1e3
M_MOD = 0.5
FS = 1e6
FC_BB = 50e3
N_MUESTRAS = 2**15

def main():
    base_dir = Path(__file__).resolve().parent.parent
    out_path = base_dir / 'results' / 'enlace_am_433mhz_antena_rx.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sdr = adi.Pluto(URI_PLUTO)
    try:
        sdr.sample_rate = int(FS)
        sdr.tx_lo = int(FC_RF)
        sdr.rx_lo = int(FC_RF)
        sdr.rx_buffer_size = int(N_MUESTRAS)
        sdr.tx_hardwaregain_chan0 = -15.0
        sdr.gain_control_mode_chan0 = 'manual'
        sdr.rx_hardwaregain_chan0 = 10.0
        t = np.arange(N_MUESTRAS, dtype=np.float64) / FS
        mensaje = np.cos(2.0 * np.pi * FM * t)
        envolvente = 1.0 + M_MOD * mensaje
        tx_bb = envolvente * np.exp(1j * 2.0 * np.pi * FC_BB * t)
        tx_samples = (tx_bb / np.max(np.abs(tx_bb))) * (2**14) * 0.5
        sdr.tx_cyclic_buffer = True
        sdr.tx(tx_samples.astype(np.complex64))
        for _ in range(4):
            _ = sdr.rx()
        rx_samples = np.asarray(sdr.rx(), dtype=np.complex64)
        i_rx = np.real(rx_samples)
        q_rx = np.imag(rx_samples)
        env_rx = np.abs(rx_samples)
        b, a = butter(4, 3e3 / (FS / 2.0), btype='low')
        demod = filtfilt(b, a, env_rx)
        demod = demod - np.mean(demod)
        if np.max(np.abs(demod)) > 0:
            demod = demod / np.max(np.abs(demod))
        ventana = np.hanning(len(rx_samples))
        freqs_mhz = (np.fft.fftshift(np.fft.fftfreq(len(rx_samples), d=1.0 / FS)) + FC_RF) / 1e6
        espectro_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(rx_samples * ventana))) / len(rx_samples), 1e-12))
        t_rx_ms = (np.arange(len(rx_samples), dtype=np.float64) / FS) * 1e3
        ref_1khz = np.cos(2.0 * np.pi * FM * (t_rx_ms / 1e3))
        fig, axs = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
        mask_iq = t_rx_ms <= 3.0
        axs[0].plot(t_rx_ms[mask_iq], i_rx[mask_iq], label='I (In-phase)', linewidth=0.8)
        axs[0].plot(t_rx_ms[mask_iq], q_rx[mask_iq], label='Q (Quadrature)', linewidth=0.8, alpha=0.8)
        axs[0].set_title('Componentes I y Q con antenas (fc = 433 MHz)')
        axs[0].set_xlabel('Tiempo (ms)')
        axs[0].set_ylabel('Amplitud')
        axs[0].set_xlim(0, 3.0)
        axs[0].grid(True, alpha=0.3)
        axs[0].legend(loc='upper right')
        axs[1].plot(freqs_mhz, espectro_db, color='#2ca02c', linewidth=0.9)
        axs[1].set_title('Espectro RX con antenas (fc = 433 MHz)')
        axs[1].set_xlabel('Frecuencia (MHz)')
        axs[1].set_ylabel('Magnitud relativa (dB)')
        axs[1].set_xlim((FC_RF - 200e3) / 1e6, (FC_RF + 200e3) / 1e6)
        axs[1].grid(True, alpha=0.3)
        axs[2].plot(t_rx_ms[mask_iq], demod[mask_iq], color='#9467bd', label='Demodulada (1 kHz)', linewidth=1.1)
        axs[2].plot(t_rx_ms[mask_iq], ref_1khz[mask_iq], '--', color='black', alpha=0.65, label='Referencia 1 kHz', linewidth=0.9)
        axs[2].set_title('Senal recuperada por envolvente (fm = 1 kHz, m = 0.5)')
        axs[2].set_xlabel('Tiempo (ms)')
        axs[2].set_ylabel('Amplitud normalizada')
        axs[2].set_xlim(0, 3.0)
        axs[2].grid(True, alpha=0.3)
        axs[2].legend(loc='upper right')
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print('Guardado:', out_path)
    finally:
        sdr.tx_destroy_buffer()
        sdr.rx_destroy_buffer()

if __name__ == '__main__':
    main()
