import numpy as np
import matplotlib.pyplot as plt

fs = 16000                 
L = 256                    
mu = 0.4                   
epsilon = 1e-6
num_samples = 16000
warmup = 2000              


np.random.seed(0)

x = np.random.randn(num_samples)
x = x / np.max(np.abs(x))

v = np.zeros(num_samples)
v[6000:10000] = 0.6 * np.random.randn(4000)


h = 0.08 * np.exp(-0.02 * np.arange(80)) * np.random.randn(80)


y = np.convolve(x, h)[:num_samples]


d = y + v


w = np.zeros(L)
x_buf = np.zeros(L)

y_hat = np.zeros(num_samples)
e = np.zeros(num_samples)

for n in range(num_samples):
    x_buf[1:] = x_buf[:-1]
    x_buf[0] = x[n]


    y_hat[n] = np.dot(w, x_buf)


    e[n] = d[n] - y_hat[n]

 
    Px = np.dot(x_buf, x_buf)
    Pe = e[n] ** 2

    
    if n < warmup or Pe < 3 * Px:
        w = w + (mu / (Px + epsilon)) * e[n] * x_buf


erle = 10 * np.log10(
    np.mean(y**2) / (np.mean(e**2) + epsilon)
)

print(f"ERLE ≈ {erle:.2f} dB")

plt.figure(figsize=(12, 9))

plt.subplot(3, 1, 1)
plt.plot(d)
plt.title("Microphone Signal (Echo + Near-end Speech)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(y_hat)
plt.title("Estimated Echo")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 3)
plt.plot(e)
plt.title("Echo Cancelled Output")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()
plt.show()

