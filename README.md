# Real-time Audio Equalizer

A graphical equalizer that runs in real time — it captures audio from your microphone, processes it with FFT, and lets you boost or cut 8 frequency bands using sliders.

## Features

- Live microphone input with low latency
- Real-time frequency spectrum display
- Equalizer response curve updated on the fly
- 8 bands: 125 Hz – 16 kHz, ±12 dB range
- Record the processed audio and save it as a `.wav` file

## Getting started

```bash
pip install -r requirements.txt
python equalizer.py
```

> Requires microphone access. Tested on Python 3.12.

## Project structure

```
equalizer.py        # main app — FFT engine, equalizer logic, GUI
test_equalizer.py   # unit tests
```

## Tech stack

Python · NumPy · SciPy · sounddevice · soundfile · Matplotlib · Tkinter
