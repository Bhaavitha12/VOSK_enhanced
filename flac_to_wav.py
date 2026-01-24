import os
import subprocess

# ✅ Correct absolute path to your ffmpeg
ffmpeg_path = r"C:\Users\Maanasa Kotte\Downloads\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\ffmpeg.exe"

# Input dataset folder (where .flac files are stored)
input_folder = r"C:\Desktop\VOSK_initial_implementation\dataset"
output_folder = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"

os.makedirs(output_folder, exist_ok=True)

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.endswith(".flac"):
            flac_path = os.path.join(root, file)
            wav_filename = os.path.splitext(file)[0] + ".wav"
            wav_path = os.path.join(output_folder, wav_filename)

            print(f"[INFO] Converting {file} → {wav_filename}")

            subprocess.run([
                ffmpeg_path, "-y", "-i", flac_path,
                "-ar", "16000", "-ac", "1", wav_path
            ], check=True)

print("[DONE] All FLAC files converted to WAV!")
