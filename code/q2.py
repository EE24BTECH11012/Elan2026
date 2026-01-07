import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
import os

def signal_processing_separation(input_file, cutoff_freq_hz):
    print(f"Loading {input_file}...")
    # 1. Load the mixed audio
    y, sr = librosa.load(input_file, sr=None, mono=True)
    
    # 2. Compute STFT
    S = librosa.stft(y, n_fft=2048, hop_length=512)
    S_mag, S_phase = librosa.magphase(S)
    
    # 3. Create Frequency Masks
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    
    # Create Binary Masks
    mask_low = (freqs < cutoff_freq_hz).astype(float)[:, np.newaxis]
    mask_high = (freqs >= cutoff_freq_hz).astype(float)[:, np.newaxis]
    
    # 4. Apply Masks
    S_sep_low = S * mask_low
    S_sep_high = S * mask_high
    
    # 5. Inverse STFT
    y_low = librosa.istft(S_sep_low, hop_length=512)
    y_high = librosa.istft(S_sep_high, hop_length=512)
    
    return y, y_low, y_high, sr, S_mag, mask_low, mask_high

def visualize_results(S_mag, mask_low, mask_high, sr, cutoff):
    plt.figure(figsize=(10, 8))
    
    # Original Spectrogram
    plt.subplot(3, 1, 1)
    librosa.display.specshow(librosa.amplitude_to_db(S_mag, ref=np.max), sr=sr, y_axis='log', x_axis='time')
    plt.axhline(y=cutoff, color='r', linestyle='--', label=f'Cutoff: {cutoff}Hz')
    plt.legend(loc='upper right')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Original Mixture (Red line = Separation Cutoff)')
    
    # Low Band Mask
    plt.subplot(3, 1, 2)
    librosa.display.specshow(mask_low, sr=sr, y_axis='log', x_axis='time')
    plt.title(f'Low Frequency Mask (< {cutoff} Hz)')
    
    # High Band Mask
    plt.subplot(3, 1, 3)
    librosa.display.specshow(mask_high, sr=sr, y_axis='log', x_axis='time')
    plt.title(f'High Frequency Mask (>= {cutoff} Hz)')
    
    plt.tight_layout()
    plt.savefig('separation_results.png')
    print("Graph saved as 'separation_results.png'")
    # plt.show()

if __name__ == "__main__":
    INPUT_FILENAME = 'input_mix.wav'
    
    CUTOFF_FREQ = 1000  
    
    if not os.path.exists(INPUT_FILENAME):
        print(f"Error: {INPUT_FILENAME} not found. Please place it in this folder.")
    else:
        original, low_source, high_source, sr, S_mag, m_low, m_high = signal_processing_separation(INPUT_FILENAME, CUTOFF_FREQ)
        
        sf.write('output_source_low.wav', low_source, sr)
        sf.write('output_source_high.wav', high_source, sr)
        
        # 3. VISUALIZE
        visualize_results(S_mag, m_low, m_high, sr, CUTOFF_FREQ)