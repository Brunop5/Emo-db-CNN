import numpy as np
import librosa
import soundfile as sf
import os
import argparse

def min_max_normalization(x):
    """Same normalization as in DataGenerator"""
    min_val = x.min()
    max_val = x.max()
    if max_val == min_val:
        return np.zeros_like(x)
    return (x - min_val) / (max_val - min_val)

def augment_spectrogram(spectrogram, noise_std=0.01):
    """Apply the same augmentation as in DataGenerator"""
    noise = np.random.normal(0, noise_std, spectrogram.shape)
    return spectrogram + noise

def spectrogram_to_audio(log_mel_spec, sr=16000, hop_length=512, n_mels=128):
    """Convert log-mel spectrogram back to audio using correct parameters"""
    # Convert log-mel back to mel spectrogram
    mel_spec = librosa.db_to_power(log_mel_spec)
    
    # Use the same n_fft as librosa's default for the given hop_length
    n_fft = 2048  # This should match what was used in transform.py
    
    # Convert mel spectrogram to magnitude spectrogram
    magnitude = librosa.feature.inverse.mel_to_stft(
        mel_spec, 
        sr=sr, 
        n_fft=n_fft
    )
    
    # Calculate expected length and truncate if necessary
    expected_length = int(log_mel_spec.shape[0] * hop_length)
    print(f"Expected audio length: {expected_length} samples ({expected_length/sr:.2f} seconds)")
    
    # Reconstruct audio using Griffin-Lim algorithm
    audio = librosa.griffinlim(magnitude, hop_length=hop_length, n_iter=60)
    
    # Truncate to expected length to avoid extra samples
    if len(audio) > expected_length:
        audio = audio[:expected_length]
        print(f"Truncated audio to {len(audio)} samples ({len(audio)/sr:.2f} seconds)")
    
    return audio

def recreate_augmented_audio(npz_path, output_dir="./", noise_std=0.01, sr=None):
    """
    Load a .npz file, apply augmentation, and recreate WAV file
    
    Args:
        npz_path: Path to the .npz file
        output_dir: Directory to save the output WAV
        noise_std: Standard deviation of noise for augmentation
        sr: Sample rate for output audio (if None, will try to extract from npz)
    """
    
    # Load the .npz file
    np_data = np.load(npz_path)
    
    # Check if original audio is available in the npz file
    if 'AUDIO_DATA' in np_data:
        print("Found original audio in npz file, using it for comparison")
        original_audio = np_data['AUDIO_DATA']
        if sr is None:
            sr = int(np_data.get('AUDIO_SAMPLE_RATE', 16000))
        
        # Save original audio for comparison
        base_name = os.path.splitext(os.path.basename(npz_path))[0]
        original_path = os.path.join(output_dir, f"{base_name}_original_from_npz.wav")
        sf.write(original_path, original_audio, sr)
        print(f"Original audio from npz saved to: {original_path}")
        
        # For augmented version, we'll still need to reconstruct from spectrogram
        # but we can use the original as a reference
        log_mel_spec = np_data['LOG_MEL_IMAGE'].astype(np.float32).T
    else:
        print("No original audio found in npz, reconstructing from spectrogram")
        # Try to get sample rate from the npz file, fallback to default
        if sr is None:
            if 'SAMPLE_RATE' in np_data:
                sr = int(np_data['SAMPLE_RATE'])
            else:
                sr = 16000  # EMO-DB default
                print(f"Warning: No sample rate found in npz, using default {sr}Hz")
        
        # Extract the log-mel spectrogram (assuming it's the first feature)
        log_mel_spec = np_data['LOG_MEL_IMAGE'].astype(np.float32).T  # (time, n_mels)
    
    print(f"Original spectrogram shape: {log_mel_spec.shape}")
    print(f"Sample rate: {sr}Hz")
    print(f"Expected duration: {log_mel_spec.shape[0] * 512 / sr:.2f} seconds")
    
    # Apply the same normalization as in DataGenerator
    log_mel_normalized = min_max_normalization(log_mel_spec)
    
    # Apply augmentation
    log_mel_augmented = augment_spectrogram(log_mel_normalized, noise_std)
    
    # Convert back to original scale (approximate)
    # This is tricky because we lost the original min/max values
    # We'll use a reasonable range for log-mel spectrograms
    log_mel_augmented_db = log_mel_augmented * 80 - 80  # Scale to typical dB range
    
    # Reconstruct audio with correct parameters
    print("Reconstructing audio from augmented spectrogram...")
    audio = spectrogram_to_audio(log_mel_augmented_db, sr=sr, hop_length=512, n_mels=128)
    
    # Create output filename
    base_name = os.path.splitext(os.path.basename(npz_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_augmented.wav")
    
    # Save the audio
    sf.write(output_path, audio, sr)
    print(f"Augmented audio saved to: {output_path}")
    
    # Also save the original for comparison (only if we didn't find original audio in npz)
    if 'AUDIO_DATA' not in np_data:
        log_mel_original_db = log_mel_normalized * 80 - 80
        audio_original = spectrogram_to_audio(log_mel_original_db, sr=sr, hop_length=512, n_mels=128)
        original_path = os.path.join(output_dir, f"{base_name}_original.wav")
        sf.write(original_path, audio_original, sr)
        print(f"Original audio saved to: {original_path}")
    else:
        original_path = os.path.join(output_dir, f"{base_name}_original_from_npz.wav")
    
    return output_path, original_path

def main():
    # ===== CONFIGURATION - MODIFY THESE VALUES =====
    NPZ_PATH = "emo-db/data-speakers/anger/EMO-DB-03/03a01Wa.npz"  # Change this to your .npz file
    OUTPUT_DIR = "emo-db"  # Output directory for WAV files
    NOISE_STD = 0.01  # Noise standard deviation (0.01 = subtle, 0.05 = more noticeable)
    SAMPLE_RATE = 16000  # Sample rate for output audio (EMO-DB uses 16kHz)
    # ================================================
    
    if not os.path.exists(NPZ_PATH):
        print(f"Error: File {NPZ_PATH} not found")
        print("Please update NPZ_PATH in the script with a valid .npz file path")
        return
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        augmented_path, original_path = recreate_augmented_audio(
            NPZ_PATH, 
            OUTPUT_DIR, 
            NOISE_STD, 
            SAMPLE_RATE
        )
        print(f"\nSuccess! You can now listen to:")
        print(f"- Original: {original_path}")
        print(f"- Augmented: {augmented_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Note: Audio reconstruction from spectrograms is approximate and may not sound exactly like the original.")

if __name__ == "__main__":
    main()
