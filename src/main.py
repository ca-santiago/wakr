# Copyright 2022 David Scripka. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Imports
import pyaudio
import numpy as np
from openwakeword.model import Model
from openwakeword.vad import VAD
import argparse
import collections
import wave
import os
from datetime import datetime, timedelta
import whisper
import torch
import vosk
import json
import threading
import sys
import colorama
from colorama import Fore, Back, Style

# --- Constants ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
WHISPER_LOCK = threading.Lock()

# --- UI Manager (SRP: Handles all Display Logic) ---
class UIManager:
    def __init__(self):
        colorama.init()
        self.lock = threading.Lock()
        self.active_tasks = {}
        self.logs = collections.deque(maxlen=15)
        self.status_line = "Initializing..."
        self.recording_bar = ""
        self.is_recording = False

    def add_task(self, task_id, description):
        with self.lock:
            self.active_tasks[task_id] = description
        self.render()

    def remove_task(self, task_id):
        with self.lock:
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]
        self.render()

    def log(self, message):
        with self.lock:
            timestamp = datetime.now().strftime("%H:%M:%S")
            if message.strip() == "":
                self.logs.append("")
            else:
                self.logs.append(f"[{timestamp}] {message}")
        self.render()

    def update_status(self, status, is_recording=False, recording_bar=""):
        self.status_line = status
        self.is_recording = is_recording
        self.recording_bar = recording_bar
        self.render()

    def render(self):
        # Construct the entire frame in memory to minimize flicker
        lines = []
        
        # 1. Header
        lines.append(f"{Back.BLUE}{Fore.WHITE}{' WAKR - Voice Command System ':^80}{Style.RESET_ALL}")
        lines.append("")

        # 2. Active Background Tasks (Whisper)
        lines.append(f"{Fore.YELLOW}PENDING TRANSCRIPTIONS:{Style.RESET_ALL}")
        with self.lock:
            if not self.active_tasks:
                lines.append(f"{Fore.LIGHTBLACK_EX}  (No active background tasks){Style.RESET_ALL}")
            else:
                for t_id, desc in self.active_tasks.items():
                    lines.append(f"  • {desc}")
        
        lines.append("")
        lines.append("-" * 80)
        lines.append("")

        # 3. Recent Logs (History)
        lines.append(f"{Fore.GREEN}SESSION HISTORY:{Style.RESET_ALL}")
        with self.lock:
            if not self.logs:
                lines.append(f"{Fore.LIGHTBLACK_EX}  (No history yet){Style.RESET_ALL}")
            else:
                for log in self.logs:
                    lines.append(f"  {log}")
        
        lines.append("")
        lines.append("=" * 80)

        # 4. Status Bar (Listening / Recording)
        if self.is_recording:
            status_color = Fore.RED
        else:
            status_color = Fore.CYAN
            
        lines.append(f"{status_color}{self.status_line}{Style.RESET_ALL}")
        if self.recording_bar:
            lines.append(self.recording_bar)

        # Move cursor to top-left and print everything
        # \033[J clears from cursor to end of screen
        output = f"\033[H" + "\n".join(lines) + "\033[J"
        sys.stdout.write(output)
        sys.stdout.flush()

# --- Argument Parsing ---
def parse_arguments():
    parser = argparse.ArgumentParser(description="WAKR - Voice Command Capture System")
    parser.add_argument(
        "--stt_engine",
        help="Speech-to-text engine to use (vosk or whisper)",
        type=str,
        default="all",
        choices=["vosk", "whisper", "all"],
        required=False
    )
    parser.add_argument(
        "--whisper_model",
        help="Whisper model size (tiny, base, small, medium, large)",
        type=str,
        default="small",
        required=False
    )
    parser.add_argument(
        "--vosk_model_path",
        help="Path to the Vosk model directory",
        type=str,
        default="./models/vosk-model-small-es-0.42",
        required=False
    )
    parser.add_argument(
        "--chunk_size",
        help="How much audio (in number of samples) to predict on at once",
        type=int,
        default=1280,
        required=False
    )
    parser.add_argument(
        "--model_path",
        help="The path of a specific model to load",
        type=str,
        default="./models/hey_glados.onnx",
        required=False
    )
    parser.add_argument(
        "--inference_framework",
        help="The inference framework to use (either 'onnx' or 'tflite'",
        type=str,
        default='onnx',
        required=False
    )
    parser.add_argument(
        "--known_mic_index",
        help="The index of the known microphone to use",
        type=int,
        default=2,
        required=False
    )
    return parser.parse_args()

# --- Audio Setup ---
def play_notification_sound(audio, sound_path="resources/short_1s.wav"):
    """
    Plays a WAV file in a non-blocking manner (threaded).
    """
    if not os.path.exists(sound_path):
        return

    def _play():
        try:
            wf = wave.open(sound_path, 'rb')
            stream = audio.open(
                format=audio.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True
            )
            chunk = 1024
            data = wf.readframes(chunk)
            while len(data) > 0:
                stream.write(data)
                data = wf.readframes(chunk)
            
            stream.stop_stream()
            stream.close()
            wf.close()
        except Exception as e:
            pass # Fail silently to not disrupt UI

    thread = threading.Thread(target=_play)
    thread.daemon = True
    thread.start()

def get_valid_input_devices(audio):
    valid_devices = []
    for i in range(audio.get_device_count()):
        dev_info = audio.get_device_info_by_index(i)
        if dev_info['maxInputChannels'] > 0:
            valid_devices.append(i)
    return valid_devices

def print_input_devices(audio, valid_devices):
    print("\nAvailable Microphones:")
    print(f"{'Index':<10} {'API':<15} {'Device Name'}")
    print("-" * 60)
    for i in valid_devices:
        dev_info = audio.get_device_info_by_index(i)
        host_api = audio.get_host_api_info_by_index(dev_info['hostApi'])['name']
        print(f"{i:<10} {host_api:<15} {dev_info['name']}")

def select_microphone(audio, valid_devices, known_index=None):
    if known_index is not None and known_index in valid_devices:
        dev_name = audio.get_device_info_by_index(known_index)['name']
        print(f"\nUsing known microphone: {dev_name} (Index {known_index})")
        return known_index

    # Only print if we need to ask the user
    print_input_devices(audio, valid_devices)
    
    while True:
        try:
            selection = input("\nSelect microphone index: ")
            if selection == "":
                print("Using default microphone.")
                return None
            mic_index = int(selection)
            if mic_index in valid_devices:
                return mic_index
            else:
                print("Invalid index. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a number.")

def get_audio_stream(audio, chunk_size, device_index):
    return audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=chunk_size, input_device_index=device_index)

# --- Model Loading ---
def load_wakeword_model(args):
    if args.model_path != "":
        return Model(wakeword_models=[args.model_path], inference_framework=args.inference_framework)
    else:
        return Model(inference_framework=args.inference_framework)

def load_vad_model():
    return VAD()

def load_whisper_model(model_name):
    print(f"Loading Whisper model '{model_name}'...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = whisper.load_model(model_name, device=device)
    print("Whisper model loaded.")
    return model

def load_vosk_model(model_path):
    if os.path.exists(model_path):
        vosk.SetLogLevel(-1)
        model = vosk.Model(model_path)
        rec = vosk.KaldiRecognizer(model, RATE)
        print(f"Vosk model loaded from '{model_path}'")
        return rec
    else:
        print(f"Warning: Vosk model not found at '{model_path}'. Vosk STT will be disabled.")
        return None

# --- Processing Functions (SRP) ---

def transcribe_audio_segment(model, audio_data):
    """
    Pure function: Takes audio data and returns transcription text.
    """
    # Convert int16 audio to float32 normalized to [-1, 1] for Whisper
    audio_float32 = audio_data.astype(np.float32) / 32768.0
    result = model.transcribe(audio_float32, fp16=False)
    return result["text"].strip()

def save_chunk_transcription(text, session_dir, session_id, chunk_index, start_ts, end_ts):
    """
    Saves the individual chunk transcription with timestamps.
    """
    filename = os.path.join(session_dir, f"whisper_chunk_{session_id}_{chunk_index}.txt")
    content = f"[{start_ts} --> {end_ts}] {text}"
    with open(filename, "w") as f:
        f.write(content)

def append_to_combined_transcript(text, session_dir, session_id):
    """
    Appends the text to the combined session transcript file.
    """
    filename = os.path.join(session_dir, f"captured_command_{session_id}_whisper_combined.txt")
    with open(filename, "a") as f:
        # Add a space separator if needed, or newline
        f.write(text + " ")

def process_whisper_task(model, audio_data, session_dir, session_id, chunk_index, start_time, duration_seconds, ui_manager):
    """
    Orchestrator for background Whisper task.
    """
    task_id = f"{session_id}_{chunk_index}"
    task_desc = f"Session {session_id} | Chunk {chunk_index} ({duration_seconds:.1f}s)"
    
    ui_manager.add_task(task_id, task_desc)
    
    with WHISPER_LOCK:
        try:
            text = transcribe_audio_segment(model, audio_data)
            
            # Calculate timestamps
            end_time = start_time + timedelta(seconds=duration_seconds)
            
            # Format: HH:MM:SS.mmm
            fmt = "%H:%M:%S.%f"
            start_str = start_time.strftime(fmt)[:-3]
            end_str = end_time.strftime(fmt)[:-3]
            
            save_chunk_transcription(text, session_dir, session_id, chunk_index, start_str, end_str)
            append_to_combined_transcript(text, session_dir, session_id)
            
            ui_manager.log(f"Whisper ({chunk_index}): {text[:50]}..." if len(text) > 50 else f"Whisper ({chunk_index}): {text}")
            
        except Exception as e:
            ui_manager.log(f"Error in Whisper task: {e}")
        finally:
            ui_manager.remove_task(task_id)

def save_wav_file(filename, audio_data, p):
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(audio_data.tobytes())
    print(f"Audio saved: {filename}")

def save_text_file(filename, text):
    with open(filename, "w") as f:
        f.write(text)

def print_banner():
    pass # Handled by UI Manager

def print_status_header():
    pass # Handled by UI Manager

# --- Main Execution ---
def main():
    # Initialize UI
    ui = UIManager()
    
    args = parse_arguments()
    
    # Audio Init
    audio = pyaudio.PyAudio()
    valid_devices = get_valid_input_devices(audio)
    mic_index = select_microphone(audio, valid_devices, args.known_mic_index)
    mic_stream = get_audio_stream(audio, args.chunk_size, mic_index)

    # Models Init
    owwModel = load_wakeword_model(args)
    vad = load_vad_model()
    
    stt_model = None # Whisper
    rec = None # Vosk

    if args.stt_engine in ["whisper", "all"]:
        stt_model = load_whisper_model(args.whisper_model)
    
    if args.stt_engine in ["vosk", "all"]:
        rec = load_vosk_model(args.vosk_model_path)

    # Make sure sessions directory exists
    os.makedirs("sessions", exist_ok=True)

    # State
    is_recording = False
    recording_buffer = []
    pre_roll_buffer = collections.deque(maxlen=5)
    silence_threshold_to_end_session = 30
    silence_counter = 0
    
    # Session State
    command_start_time = None
    session_id = None
    session_dir = None
    
    # Whisper chunking state
    silence_threshold_whisper_chunk = 15
    recording_buffer_whisper_offset = 0
    whisper_file_chunk_index = 0

    # Loop
    try:
        while True:
            # Get audio
            audio_data = np.frombuffer(mic_stream.read(args.chunk_size), dtype=np.int16)
            pre_roll_buffer.append(audio_data)

            if not is_recording:
                # --- LISTENING MODE ---
                prediction = owwModel.predict(audio_data)
                
                detected = False
                detected_model = ""
                for mdl in owwModel.prediction_buffer.keys():
                    scores = list(owwModel.prediction_buffer[mdl])
                    if scores[-1] > 0.5:
                        detected = True
                        detected_model = mdl
                        break
                
                if detected:
                    is_recording = True
                    recording_buffer = list(pre_roll_buffer)
                    silence_counter = 0
                    
                    # Initialize Session
                    command_start_time = datetime.now()
                    session_id = command_start_time.strftime("%Y%m%d_%H%M%S")
                    session_dir = os.path.join("sessions", session_id)
                    os.makedirs(session_dir, exist_ok=True)
                    
                    # Play notification sound
                    play_notification_sound(audio)
                    
                    ui.log(" ")
                    ui.log(f"--- NEW SESSION: {session_id} ---")
                    ui.log(f"WAKEWORD DETECTED: {detected_model}")
                    continue

                # Status update
                status_text = f"Listening... | {list(owwModel.prediction_buffer.keys())[0]} | {list(owwModel.prediction_buffer.values())[0][-1]:.4f}"
                ui.update_status(status_text, is_recording=False)

            else:
                # --- RECORDING MODE ---
                recording_buffer.append(audio_data)
                vad_score = vad.predict(audio_data)
                
                if vad_score < 0.5:
                    silence_counter += 1
                else:
                    silence_counter = 0
                
                # STT Display
                text_display = ""
                if rec is not None:
                    if rec.AcceptWaveform(audio_data.tobytes()):
                        pass 
                    else:
                        partial = json.loads(rec.PartialResult())
                        text_display = partial['partial']
                elif stt_model is not None:
                    text_display = "(Processing...)"

                # Progress Bar
                bar_length = 20
                filled_length = int(bar_length * silence_counter // silence_threshold_to_end_session)
                bar = "█" * filled_length + "-" * (bar_length - filled_length)
                
                status_text = f"Recording... VAD: {vad_score:.2f} | {text_display}"
                recording_bar = f"[{bar}] Silence: {silence_counter}/{silence_threshold_to_end_session}"
                ui.update_status(status_text, is_recording=True, recording_bar=recording_bar)

                # Whisper Chunking
                # Use == to trigger exactly once when the threshold is reached
                if silence_counter == silence_threshold_whisper_chunk and stt_model is not None:
                    chunk_data = recording_buffer[recording_buffer_whisper_offset:]
                    
                    if chunk_data:
                        ui.log("Queued background transcription (Chunk)...")
                        
                        # Calculate start time for this chunk
                        offset_seconds = (recording_buffer_whisper_offset * args.chunk_size) / RATE
                        chunk_start_time = command_start_time + timedelta(seconds=offset_seconds)
                        
                        audio_for_thread = np.concatenate(chunk_data)
                        duration_seconds = len(audio_for_thread) / RATE
                        
                        # Update offset for next chunk
                        recording_buffer_whisper_offset = len(recording_buffer)
                        
                        thread = threading.Thread(
                            target=process_whisper_task, 
                            args=(stt_model, audio_for_thread, session_dir, session_id, whisper_file_chunk_index, chunk_start_time, duration_seconds, ui)
                        )
                        thread.daemon = True
                        thread.start()
                        
                        whisper_file_chunk_index += 1

                # End of Command
                if silence_counter >= silence_threshold_to_end_session:
                    is_recording = False
                    ui.log("END OF COMMAND")

                    # Use the session_id which is the timestamp of start
                    filename = os.path.join(session_dir, f"captured_command_{session_id}.wav")
                    
                    full_audio = np.concatenate(recording_buffer)
                    save_wav_file(filename, full_audio, audio)

                    # Vosk Final
                    if rec is not None:
                        final_res = json.loads(rec.FinalResult())
                        vosk_text = final_res['text']
                        ui.log(f"Vosk Transcript: {vosk_text}")
                        
                        save_text_file(os.path.join(session_dir, f"captured_command_{session_id}_vosk.txt"), vosk_text)

                    # Whisper Background (Final Chunk) - REMOVED to avoid silence hallucinations
                    # The final chunk usually contains mostly silence which causes Whisper to hallucinate "Thank you"
                    
                    # Reset whisper chunking state
                    whisper_file_chunk_index = 0
                    recording_buffer_whisper_offset = 0

                    ui.log("Resuming listening...")
                    owwModel.reset()

    except KeyboardInterrupt:
        print("\n\nStopping...")
        mic_stream.stop_stream()
        mic_stream.close()
        audio.terminate()

    except KeyboardInterrupt:
        print("\n\nStopping...")
        mic_stream.stop_stream()
        mic_stream.close()
        audio.terminate()

if __name__ == "__main__":
    main()

