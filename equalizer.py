from functools import wraps

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import ttk
import soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy import signal
from threading import Lock
import queue
from typing import Tuple
import time

# Zoptymalizowane parametry dla mniejszej latencji
SAMPLE_RATE = 44100
CHUNK_SIZE = 1024
CHANNELS = 1
DTYPE = np.float32
UPDATE_INTERVAL = 15


EQ_BANDS = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
DEFAULT_Q = 1.0
MAX_GAIN = 12

class OptimizedFFT:
    """Zoptymalizowana implementacja FFT z pre-obliczonymi współczynnikami"""

    def __init__(self, n: int):
        self.n = n
        # Pre-obliczamy współczynniki dla lepszej wydajności
        self.twiddle_factors = np.exp(-2j * np.pi * np.arange(n // 2) / n)
        self.bit_reversed_indices = self._create_bit_reversed_indices(n)

    def _create_bit_reversed_indices(self, n: int) -> np.ndarray:
        """Tworzy tablicę indeksów w kolejności odwróconej bitowo"""
        indices = np.arange(n)
        bits = int(np.log2(n))
        return sum(((indices >> i) & 1) << (bits - 1 - i) for i in range(bits))

    def timeit(func):
        @wraps(func)
        def timeit_wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()
            total_time = end_time - start_time
            print(f'Function {func.__name__} Took {total_time:.8f} seconds')
            return result

        return timeit_wrapper

    @timeit
    def fft(self, x: np.ndarray) -> np.ndarray:
        """Wykonuje FFT na sygnale wejściowym"""
        x = x.astype(np.complex128)
        x = x[self.bit_reversed_indices]

        stage = 1
        while stage < self.n:
            for i in range(0, self.n, 2 * stage):
                for j in range(stage):
                    idx = i + j
                    twiddle = self.twiddle_factors[j * self.n // (2 * stage)]
                    temp = x[idx]
                    x[idx] = temp + twiddle * x[idx + stage]
                    x[idx + stage] = temp - twiddle * x[idx + stage]
            stage *= 2

        return x

    @timeit
    def nump_fft(self, x: np.ndarray) -> np.ndarray:
        return np.fft.rfft(x)


class GaussianEqualizer:
    """Equalizer implementujący filtry Gaussa dla każdego pasma częstotliwości"""

    def __init__(self, bands: list, sample_rate: int, chunk_size: int):
        self.bands = np.array(bands)
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.gains = np.zeros(len(bands))  # Wzmocnienia w dB dla każdego pasma
        self.enabled = True

        # Pre-oblicz częstotliwości FFT i maski Gaussa
        self.frequencies = np.fft.rfftfreq(chunk_size, 1 / sample_rate)
        self.gaussian_masks = self._create_gaussian_masks()

    def _create_gaussian_masks(self) -> np.ndarray:
        """
        Tworzy symetryczne maski Gaussa skupione wokół częstotliwości środkowych.
        """
        masks = np.zeros((len(self.bands), len(self.frequencies)))

        for i, center_freq in enumerate(self.bands):
            # Używamy logarytmu częstotliwości dla lepszej symetrii
            log_frequencies = np.log10(self.frequencies)
            log_center = np.log10(center_freq)

            # Szerokość pasma w skali logarytmicznej
            if center_freq < 250:
                bandwidth = 0.3  # szersze dla niskich częstotliwości
            elif center_freq < 2000:
                bandwidth = 0.2
            else:
                bandwidth = 0.15  # węższe dla wysokich częstotliwości

            # Tworzymy maskę Gaussa w skali logarytmicznej
            masks[i] = np.exp(-0.5 * ((log_frequencies - log_center) / bandwidth) ** 2)

            # Normalizacja maski
            masks[i] = masks[i] / np.max(masks[i])

        return masks

    def process(self, fft_data: np.ndarray) -> np.ndarray:
        """Aplikuje equalizer do danych FFT"""
        if not self.enabled:
            return fft_data

        # Konwersja wzmocnień z dB na mnożniki liniowe
        linear_gains = 10 ** (self.gains / 20)

        # Aplikuj wzmocnienie dla każdego pasma
        eq_response = np.ones_like(self.frequencies)
        for i, gain in enumerate(linear_gains):
            eq_response += (gain - 1) * self.gaussian_masks[i]

        return fft_data * eq_response






class AudioProcessor:
    def __init__(self):
        self.fft_processor = OptimizedFFT(CHUNK_SIZE)
        self.equalizer = GaussianEqualizer(EQ_BANDS, SAMPLE_RATE, CHUNK_SIZE)
        self.window = signal.windows.hann(CHUNK_SIZE)

        self.is_recording = False
        self.original_buffer = []
        self.processed_buffer = []
        self.overlap = CHUNK_SIZE // 2  # 50% nakładania się ramek
        self.previous_chunk = np.zeros(self.overlap)

        # Użyj mniejszej kolejki dla zmniejszenia opóźnień
        self.audio_queue = queue.Queue(maxsize=2)
        self.lock = Lock()

    def audio_callback(self, indata: np.ndarray, frames: int,
                       time_info: dict, status: sd.CallbackFlags) -> None:
        """Callback z niskim priorytetem dla danych"""
        if status:
            print(status)

        # Jeśli kolejka jest pełna, usuń stare dane
        try:
            self.audio_queue.put_nowait(indata.copy())
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(indata.copy())
            except:
                pass

    def start_stream(self):
        """Konfiguracja strumienia z niską latencją"""
        self.input_stream = sd.InputStream(
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            blocksize=CHUNK_SIZE,
            dtype=DTYPE,
            callback=self.audio_callback,
            latency='low'  # Wymuszamy niską latencję
        )
        self.input_stream.start()

    def process_audio(self) -> Tuple[np.ndarray, np.ndarray]:
        try:
            audio_chunk = self.audio_queue.get_nowait().flatten()

            # Zachowaj oryginalny sygnał przed przetworzeniem
            if self.is_recording:
                self.original_buffer.append(audio_chunk.copy())
                # Zapisujemy maksymalną amplitudę oryginalnego sygnału
                original_amplitude = np.max(np.abs(audio_chunk))

            # Przetwarzanie FFT
            windowed = audio_chunk * self.window


            #fft_data = self.fft_processor.nump_fft(windowed)
            fft_data = self.fft_processor.fft(windowed)

            fft_data = fft_data[:CHUNK_SIZE // 2 + 1]

            # Aplikuj equalizer
            eq_data = self.equalizer.process(fft_data)

            # Konwertuj z powrotem do dziedziny czasu
            if self.is_recording:
                # Rekonstrukcja z zachowaniem właściwej amplitudy
                processed_chunk = self.reconstruct_signal(
                    eq_data,
                    audio_chunk.shape[0],
                    original_amplitude
                )
                # Zastosuj metodę overlap-add
                processed_chunk[:self.overlap] += self.previous_chunk
                self.previous_chunk = processed_chunk[-self.overlap:].copy()

                self.processed_buffer.append(processed_chunk[:-self.overlap])

            magnitudes = np.abs(eq_data)
            return self.equalizer.frequencies, magnitudes

        except queue.Empty:
            return np.array([]), np.array([])

    def reconstruct_signal(self, freq_data: np.ndarray, original_length: int,
                           original_amplitude: float = 1.0) -> np.ndarray:
        """
        Rekonstruuje sygnał w dziedzinie czasu z prawidłowym skalowaniem amplitudy.

        Args:
            freq_data: Dane w dziedzinie częstotliwości po equalizacji
            original_length: Oryginalna długość fragmentu audio
            original_amplitude: Maksymalna amplituda oryginalnego sygnału, używana do normalizacji

        Returns:
            Zrekonstruowany sygnał w dziedzinie czasu
        """
        full_spectrum = np.concatenate([freq_data, np.conj(freq_data[-2:0:-1])])

        # Wykonujemy ifft
        time_signal = np.fft.ifft(full_spectrum).real[:original_length]

        # Normalizacja sygnału
        if np.max(np.abs(time_signal)) > 0:
            time_signal = time_signal * (original_amplitude / np.max(np.abs(time_signal)))

        return time_signal

    def start_recording(self):
        """Rozpoczyna nagrywanie"""
        self.is_recording = True
        self.original_buffer = []
        self.processed_buffer = []

    def stop_recording(self):
        if not self.is_recording:
            return

        self.is_recording = False
        if len(self.original_buffer) > 0:
            # Łączymy fragmenty z prawidłowym próbkowaniem
            original_signal = np.concatenate(self.original_buffer)
            processed_signal = np.concatenate(self.processed_buffer)

            # Upewniamy się, że sygnały mają tę samą długość
            min_length = min(len(original_signal), len(processed_signal))
            # original_signal = original_signal[:min_length]
            processed_signal = processed_signal[:min_length]

            timestamp = time.strftime("%Y%m%d-%H%M%S")

            # Zapisujemy z prawidłową częstotliwością próbkowania
            sf.write(f'original_{timestamp}.wav', original_signal, SAMPLE_RATE)
            sf.write(f'processed_{timestamp}.wav', processed_signal, SAMPLE_RATE)

            self.original_buffer = []
            self.processed_buffer = []
            self.previous_chunk = np.zeros(self.overlap)


class EqualizerGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Low-latency Equalizer")

        # Konfiguracja dla lepszej wydajności
        self.root.update_idletasks()
        self.root.after(100, self.root.attributes, '-topmost', False)

        self.audio_processor = AudioProcessor()
        self.setup_gui()
        self.audio_processor.start_stream()

    def setup_gui(self):
        """
        Konfiguracja GUI z dwoma wykresami: widmem częstotliwości i charakterystyką equalizera
        """
        # Frame equalizera (suwaki) pozostaje bez zmian
        eq_frame = ttk.LabelFrame(self.root, text="Equalizer Bands")
        eq_frame.pack(padx=5, pady=2, fill="x")

        # Suwaki equalizera
        self.sliders = []
        for i, freq in enumerate(EQ_BANDS):
            frame = ttk.Frame(eq_frame)
            frame.pack(side=tk.LEFT, padx=2)

            freq_label = f"{freq}Hz" if freq < 1000 else f"{freq / 1000}kHz"
            ttk.Label(frame, text=freq_label).pack()

            # Tworzymy domknięcie (closure) aby zachować wartość i
            def create_callback(index):
                return lambda x: self.on_slider_change(index, x)

            slider = ttk.Scale(
                frame,
                from_=MAX_GAIN,
                to=-MAX_GAIN,
                length=150,
                orient=tk.VERTICAL,
                command=create_callback(i)
            )
            slider.set(0)
            slider.pack()
            self.sliders.append(slider)

        # Frame dla obu wykresów
        plots_frame = ttk.Frame(self.root)
        plots_frame.pack(padx=5, pady=2, fill="both", expand=True)

        # Tworzymy dwa subploty
        self.fig = Figure(figsize=(10, 6))

        # Górny wykres - widmo częstotliwości
        self.ax_spectrum = self.fig.add_subplot(211)
        self.line_spectrum, = self.ax_spectrum.semilogx([], [])

        self.ax_spectrum.set_xlim(100, SAMPLE_RATE / 2)
        self.ax_spectrum.set_ylim(0, 5)
        self.ax_spectrum.grid(True)
        self.ax_spectrum.set_xticks([100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        self.ax_spectrum.set_xticklabels(['100', '200', '500', '1k', '2k', '5k', '10k', '20k'])
        self.ax_spectrum.set_title('Real-time Frequency Spectrum')
        self.ax_spectrum.set_ylabel('Magnitude')

        # Dolny wykres - charakterystyka equalizera
        self.ax_response = self.fig.add_subplot(212)
        self.line_response, = self.ax_response.semilogx([], [], 'r-', linewidth=2)

        self.ax_response.set_xlim(100, SAMPLE_RATE / 2)
        self.ax_response.set_ylim(-MAX_GAIN - 3, MAX_GAIN + 3)  # Zakres od -15 do +15 dB
        self.ax_response.grid(True)
        self.ax_response.set_xticks([100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        self.ax_response.set_xticklabels(['100', '200', '500', '1k', '2k', '5k', '10k', '20k'])
        self.ax_response.set_title('Equalizer Response Curve')
        self.ax_response.set_xlabel('Frequency [Hz]')
        self.ax_response.set_ylabel('Gain [dB]')

        # Linia 0 dB dla odniesienia
        self.ax_response.axhline(y=0, color='k', linestyle='--', alpha=0.5)

        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plots_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Rozpocznij aktualizację wykresów
        self.update_plot()

        # Dodajemy frame dla kontrolek nagrywania
        recording_frame = ttk.LabelFrame(self.root, text="Recording")
        recording_frame.pack(padx=5, pady=2, fill="x")

        # Przycisk nagrywania
        self.record_button = ttk.Button(
            recording_frame,
            text="Start Recording",
            command=self.toggle_recording
        )
        self.record_button.pack(side=tk.LEFT, padx=5)

        # Status nagrywania
        self.recording_status = ttk.Label(
            recording_frame,
            text="Not Recording",
            foreground="gray"
        )
        self.recording_status.pack(side=tk.LEFT, padx=5)

    def toggle_recording(self):
        """Przełącza stan nagrywania"""
        if not self.audio_processor.is_recording:
            self.audio_processor.start_recording()
            self.record_button.configure(text="Stop Recording")
            self.recording_status.configure(
                text="Recording...",
                foreground="red"
            )
        else:
            self.audio_processor.stop_recording()
            self.record_button.configure(text="Start Recording")
            self.recording_status.configure(
                text="Not Recording",
                foreground="gray"
            )

    def on_slider_change(self, index: int, value: str):
        gain = float(value)
        self.audio_processor.equalizer.gains[index] = gain

        eq_freqs = self.audio_processor.equalizer.frequencies
        eq_response = self.calculate_equalizer_response(eq_freqs)

        self.line_response.set_data(eq_freqs, eq_response)
        self.canvas.draw_idle()

    def update_plot(self):
        try:
            # Aktualizacja widma częstotliwości
            frequencies, magnitudes = self.audio_processor.process_audio()
            if len(frequencies) > 0:
                self.line_spectrum.set_data(frequencies, magnitudes)

            # Aktualizacja charakterystyki equalizera
            eq_freqs = self.audio_processor.equalizer.frequencies
            eq_response = self.calculate_equalizer_response(eq_freqs)
            self.line_response.set_data(eq_freqs, eq_response)

            self.canvas.draw_idle()

        except Exception as e:
            print(f"Error updating plot: {e}")

        self.root.after(UPDATE_INTERVAL, self.update_plot)

    def on_closing(self):
        self.audio_processor.input_stream.stop()
        self.audio_processor.input_stream.close()
        self.root.destroy()

    def calculate_equalizer_response(self, frequencies):
        """
        Oblicza charakterystykę equalizera z dostosowanymi parametrami dla niskich częstotliwości.
        Zapewnia silniejsze wzmocnienie w paśmie basowym przy zachowaniu kontroli nad szerokością filtru.
        """
        response = np.zeros_like(frequencies)

        for i, gain in enumerate(self.audio_processor.equalizer.gains):
            center_freq = EQ_BANDS[i]

            if center_freq < 250:
                q_factor = 1.5
                exp_factor = -1.5
            elif center_freq < 2000:
                q_factor = 4.0
                exp_factor = -2.0
            else:
                q_factor = 5.0
                exp_factor = -2.0

            bandwidth = center_freq / q_factor
            gaussian = np.exp(exp_factor * ((frequencies - center_freq) / bandwidth) ** 2)

            # Dodatkowe wzmocnienie dla najniższych częstotliwości
            if center_freq < 130:
                gain = gain * 1.1

            response += (gain * gaussian)

        return response

def main():
    root = tk.Tk()
    app = EqualizerGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()