import numpy as np
import matplotlib.pyplot as plt
from equalizer import GaussianEqualizer

# Stałe
SAMPLE_RATE = 44100
CHUNK_SIZE = 512
EQ_BANDS = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
MAX_GAIN = 12


def generate_test_signal(duration=1.0):
    """
    Generuje sygnał testowy złożony z sinusoid o częstotliwościach EQ_BANDS
    """
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration))
    signal = np.zeros_like(t)

    # Dodaj składowe o częstotliwościach odpowiadających pasmom EQ
    for freq in EQ_BANDS:
        signal += np.sin(2 * np.pi * freq * t)

    # Normalizuj sygnał
    signal = signal / np.max(np.abs(signal))
    return signal


def test_equalizer_single_band(band_index):
    """
    Test equalizera dla pojedynczego podniesionego suwaka
    """
    # Generuj sygnał testowy
    test_signal = generate_test_signal()

    # Przygotuj equalizer
    equalizer = GaussianEqualizer(EQ_BANDS, SAMPLE_RATE, CHUNK_SIZE)
    equalizer.gains = np.zeros(len(EQ_BANDS))
    equalizer.gains[band_index] = MAX_GAIN  # Podnosimy tylko jeden suwak

    # Przetwarzaj sygnał w fragmentach (chunks)
    num_chunks = len(test_signal) // CHUNK_SIZE
    original_spectrum = np.zeros(CHUNK_SIZE // 2 + 1)
    processed_spectrum = np.zeros(CHUNK_SIZE // 2 + 1)

    for i in range(num_chunks):
        chunk = test_signal[i * CHUNK_SIZE:(i + 1) * CHUNK_SIZE]
        # Oblicz FFT dla oryginalnego sygnału
        original_fft = np.fft.rfft(chunk * np.hanning(CHUNK_SIZE))
        # Przetwórz przez equalizer
        processed_fft = equalizer.process(original_fft)

        # Uśrednij widma
        original_spectrum += np.abs(original_fft)
        processed_spectrum += np.abs(processed_fft)

    # Uśrednij po wszystkich fragmentach
    original_spectrum /= num_chunks
    processed_spectrum /= num_chunks

    # Konwertuj na dB
    original_db = 20 * np.log10(original_spectrum + 1e-10)
    processed_db = 20 * np.log10(processed_spectrum + 1e-10)

    # Rysuj wykresy
    plt.figure(figsize=(12, 6))
    frequencies = np.fft.rfftfreq(CHUNK_SIZE, 1 / SAMPLE_RATE)

    plt.semilogx(frequencies, original_db, label='Oryginalny sygnał', alpha=0.7)
    plt.semilogx(frequencies, processed_db, label=f'Po EQ (pasmo {EQ_BANDS[band_index]}Hz)', alpha=0.7)

    plt.grid(True)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Magnitude [dB]')
    plt.title(f'Test equalizera - podniesiony suwak {EQ_BANDS[band_index]}Hz')
    plt.legend()
    plt.axvline(x=EQ_BANDS[band_index], color='r', linestyle='--', alpha=0.5)
    plt.show()


if __name__ == "__main__":
    # Testuj dla kilku wybranych pasm
    test_bands = [0, 3, 7]  # Test dla 125Hz, 1kHz i 16kHz
    for band_index in test_bands:
        test_equalizer_single_band(band_index)
