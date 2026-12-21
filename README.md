# Proyecto Segundo Parcial: AM con ADALM-Pluto

- **Asignatura:** Electronica II (TEP220342) - Cuarto Semestre, Paralelo A
- **Docente:** Mgs. Giovanny Cuzco
- **Grupo:** Grupo 1
- **Proyecto asignado:** Transmision y recepcion de AM en banda base con ADALM-Pluto y Python
- **Integrantes:**
  - Luis Fernando Daquilema Yambay
  - William Saul Torres Wilcapi
  - Juan Jose Vargas Nunez

## Objetivo del proyecto
Desarrollar un enlace de modulacion AM a 433 MHz utilizando el transceptor ADALM-Pluto y Python con antenas en mesa (autorizacion expresa del docente Mgs. Giovanny Cuzco, en reemplazo del lazo cerrado por cable con atenuador). El sistema permite analizar en banda base las componentes I/Q, verificar el espectro mediante FFT y validar la demodulacion por envolvente (0-3 ms frente a referencia de 1 kHz) junto a una simulacion sintetica.

## Estructura del repositorio
- src/simulacion_am.py: simulacion base de senal AM, espectro FFT y demodulacion.
- src/enlace_am_pluto.py: transmision y recepcion AM a 433 MHz con antenas del ADALM-Pluto.
- results/simulacion_am_433mhz.png: grafica de simulacion AM.
- results/enlace_am_433mhz_antena_rx.png: captura RX con antenas (I/Q, FFT y demodulada 0-3 ms).
