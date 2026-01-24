import os
import wave
import json
from vosk import Model, KaldiRecognizer

# Path to vosk model (downloaded separately)
# Example: "vosk-model-small-en-us-0.15"
model_path = r"C:\Desktop\VOSK_initial_implementation\vosk-model-small-en-us-0.15"

# Path to wav dataset
wav_folder = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"
output_folder = r"C:\Desktop\VOSK_initial_implementation\transcripts"

# Load VOSK model
if not os.path.exists(model_path):
    print("[ERROR] Model not found, please download from https://alphacephei.com/vosk/models")
    exit(1)

model = Model(model_path)
os.makedirs(output_folder, exist_ok=True)

# Process each WAV file
for file in os.listdir(wav_folder):
    if file.endswith(".wav"):
        wav_path = os.path.join(wav_folder, file)
        txt_path = os.path.join(output_folder, file.replace(".wav", ".txt"))

        print(f"[INFO] Transcribing {file} ...")

        wf = wave.open(wav_path, "rb")
        rec = KaldiRecognizer(model, wf.getframerate())

        results = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                results.append(json.loads(rec.Result()))
        results.append(json.loads(rec.FinalResult()))

        # Extract text
        transcript = " ".join([res.get("text", "") for res in results])

        # Save transcript
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        print(f"[DONE] Saved transcript → {txt_path}")

print("[COMPLETE] All transcripts generated!")
