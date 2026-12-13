import os
import adi
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

# --- Parámetros del proyecto ---
URI_PLUTO = "ip:192.168.2.1"  # Ajustar si iio_info -s muestra una URI usb:...
FC_RF = 433e6                   # Frecuencia de portadora RF: 433 MHz
FM = 1e3                        # Tono modulante: 1 kHz
M_MOD = 0.5                     # Índice de modulación: m = 0.5
FS = 1e6                        # Frecuencia de muestreo baseband (1 MSPS)
FC_BB = 50e3                    # Portadora IF en baseband para evitar DC offset (50 kHz)
N_MUESTRAS = 2**15              # Tamaño de buffer (32768 muestras)

sdr = adi.Pluto(URI_PLUTO)

try:
    # Configuración de relojes y frecuencias centrales TX / RX
    sdr.sample_rate = int(FS)
    sdr.tx_lo = int(FC_RF)
    sdr.rx_lo = int(FC_RF)

    # Ganancias conservadoras (recordar usar atenuador SMA de 30 dB en lazo cerrado)
    sdr.tx_hardwaregain_chan0 = -15.0
    sdr.gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = 10.0

    # Generación de señal AM compleja en baseband
    t = np.arange(N_MUESTRAS) / FS
    mensaje = np.cos(2 * np.pi * FM * t)
    envolvente = 1.0 + M_MOD * mensaje
    tx_bb = envolvente * np.exp(1j * 2 * np.pi * FC_BB * t)

    # Normalizar para evitar saturación del DAC del Pluto
    tx_samples = (tx_bb / np.max(np.abs(tx_bb))) * (2**14) * 0.5

    # Transmisión cíclica y captura RX
    sdr.tx_cyclic_buffer = True
    sdr.tx(tx_samples.astype(np.complex64))

    # Descartar primeras capturas para estabilizar buffers
    for _ in range(4):
        _ = sdr.rx()
    rx_samples = sdr.rx()

    # Demodulación de envolvente en baseband
    envolvente_rx = np.abs(rx_samples)
    b, a = butter(4, 3e3 / (FS / 2), btype="low")
    demod = filtfilt(b, a, envolvente_rx)
    demod = demod - np.mean(demod)
    if np.max(np.abs(demod)) > 0:
        demod = demod / np.max(np.abs(demod))

    # Espectro de la señal recibida
    freqs_mhz = (np.fft.fftshift(np.fft.fftfreq(len(rx_samples), d=1 / FS)) + FC_RF) / 1e6
    espectro_db = 20 * np.log10(
        np.abs(np.fft.fftshift(np.fft.fft(rx_samples))) / len(rx_samples) + 1e-12
    )

    t_rx_ms = (np.arange(len(rx_samples)) / FS) * 1e3

    fig, axs = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)

    axs[0].plot(freqs_mhz, espectro_db, color="#2ca02c", linewidth=0.9)
    axs[0].set_title(f"Espectro RX en lazo cerrado (fc = {FC_RF/1e6:.0f} MHz | atenuador 30 dB)")
    axs[0].set_xlabel("Frecuencia (MHz)")
    axs[0].set_ylabel("Magnitud relativa (dB)")
    axs[0].set_xlim((FC_RF - 200e3) / 1e6, (FC_RF + 200e3) / 1e6)
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(t_rx_ms, demod, color="#9467bd", linewidth=1.1, label="Señal demodulada (1 kHz)")
    axs[1].set_title(f"Señal recuperada por envolvente (fm = {FM/1e3:.0f} kHz | m = {M_MOD})")
    axs[1].set_xlabel("Tiempo (ms)")
    axs[1].set_ylabel("Amplitud normalizada")
    axs[1].set_xlim(0, 3.0)
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="upper right")

    ruta_salida = os.path.join("..", "results", "enlace_am_433mhz_rx.png")
    plt.savefig(ruta_salida, dpi=150)
    plt.show()

finally:
    sdr.tx_destroy_buffer()
    sdr.rx_destroy_buffer()