import sys
import os
import numpy as np
from scipy.io import wavfile
import imageio_ffmpeg
import subprocess

def load_audio_ffmpeg(file, sr=16000):
    """
    Read an audio file as a float32 numpy array using the ffmpeg binary from imageio-ffmpeg.
    This avoids relying on system PATH or 'ffmpeg' command availability.
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    
    try:
        # This command decodes the audio to raw 16-bit signed integer PCM, 
        # mono channel, at the specified sample rate, and writes to stdout.
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-threads", "0",
            "-i", file,
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", str(sr),
            "-"
        ]
        
        # Run the command
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
        
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e

    # Convert raw bytes to numpy array
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

def trim_audio(input_path, output_path, duration_sec=1.0):
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not found.")
        return

    try:
        print(f"Loading '{input_path}' using ffmpeg...")
        
        # Use our custom loader that points directly to the ffmpeg binary
        audio_data = load_audio_ffmpeg(input_path)
        rate = 16000
        
        # Calculate samples
        num_samples = int(rate * duration_sec)
        
        if len(audio_data) < num_samples:
            print(f"Warning: File is shorter than {duration_sec}s. Saving original length.")
            trimmed_data = audio_data
        else:
            trimmed_data = audio_data[:num_samples]
        
        # Convert back to int16 for saving
        trimmed_data_int16 = (trimmed_data * 32767).astype(np.int16)

        print(f"Saving to '{output_path}'...")
        wavfile.write(output_path, rate, trimmed_data_int16)
        print(f"Success! Saved to: {output_path}")
        
    except Exception as e:
        print(f"Error processing file: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python trim_audio.py <input_file> [output_file]")
        sys.exit(1)
        
    input_file = sys.argv[1]
    
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        base, ext = os.path.splitext(input_file)
        output_file = f"{base}_1s.wav"
    
    trim_audio(input_file, output_file, duration_sec=1.0)
