import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
frequency = 1
duration = 3
sampling_rate = 1000
num_samples = int(duration * sampling_rate)
t = np.linspace(0, duration, num_samples, endpoint=False)
triangle_signal = signal.sawtooth(2 * np.pi * frequency * t, width=0.5)
plt.figure(figsize=(8, 4))
plt.plot(t, triangle_signal, label='Triangle Signal')

plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('3-Period Segment of Triangle Signal') 
plt.xlim(0, 3 / frequency)
plt.grid(True)
plt.show()
square_signal = np.sign(np.sin(2 * np.pi * frequency * t))
plt.figure(figsize=(8, 4))
plt.plot(t, square_signal, label='Square Signal')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('3-Period Segment of Square Signal')
plt.xlim(0, 3 / frequency)
plt.grid(True)
plt.show()
correlation = np.correlate(triangle_signal, square_signal, mode='full')
plt.figure(figsize=(8, 4))
plt.plot(correlation)
plt.xlabel('Shift')
plt.ylabel('Correlation')
plt.title('Cross-correlation between Triangle and Square Signals')
plt.grid(True)
plt.show()
