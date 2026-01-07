Acoustic Echo Cancellation using NLMS Algorithm
------------------------------------------------

1. Description

This project implements an Acoustic Echo Cancellation (AEC) system using the
Normalized Least Mean Squares (NLMS) adaptive filtering algorithm. The goal is to
estimate and cancel acoustic echo generated due to coupling between a loudspeaker
and a microphone in hands-free communication systems.

The project also includes a frequency-domain signal processing module that
demonstrates audio source separation using Short-Time Fourier Transform (STFT)
and frequency-based masking. This helps in understanding spectral analysis and
filtering concepts commonly used in DSP applications.

Double-talk detection is included to improve robustness when both near-end and
far-end speakers are active simultaneously.


2. Requirements

- Python 3.x
- numpy
- matplotlib
- librosa
- soundfile

Install dependencies using:
pip install numpy matplotlib librosa soundfile


3. Project Files

.
├── aec_nlms.py
├── source_separation.py
├── input_mix.wav
├── output_source_low.wav
├── output_source_high.wav
├── separation_results.png
└── README.txt


4. Running the Code

Acoustic Echo Cancellation:
python aec_nlms.py

Frequency-Based Source Separation:
python source_separation.py


5. Output

Acoustic Echo Cancellation:
- Microphone signal (echo + near-end speech)
- Estimated echo signal
- Echo-cancelled output signal
- Time-domain visualizations

Source Separation:
- output_source_low.wav  -> Low-frequency component
- output_source_high.wav -> High-frequency component
- separation_results.png -> Spectrogram and frequency masks


6. Notes

- Adaptive filter length and NLMS step size can be adjusted in aec_nlms.py
- The AEC simulation includes a double-talk region
- Cutoff frequency for source separation can be modified in source_separation.py
- Frequency-based separation works best when sources occupy different bands


7. Limitations

- NLMS performance depends on step size and echo path characteristics
- Frequency-based source separation cannot perfectly separate overlapping spectra
- Real-time deployment requires optimization for embedded platforms


8. Conclusion

This project demonstrates key Digital Signal Processing (DSP) concepts including
adaptive filtering, echo cancellation, time–frequency analysis, and spectral
masking. It provides a strong foundation for advanced applications such as
real-time echo cancellation and speech enhancement.
