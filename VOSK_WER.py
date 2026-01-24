import os
import wave
import json
from vosk import Model, KaldiRecognizer
from jiwer import wer

# --------------------------
# Paths (update if needed)
# --------------------------
model_path = r"C:\Desktop\VOSK_initial_implementation\vosk-model-small-en-us-0.15"
wav_folder = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"
transcript_file = r"C:\Desktop\VOSK_initial_implementation\dataset\84-121123.trans.txt"

# --------------------------
# Load VOSK model
# --------------------------
print("Loading model...")
model = Model(model_path)

# --------------------------
# Load ground truth transcripts
# --------------------------
ground_truth = {}
with open(transcript_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            audio_id, text = parts
            # Key: exact filename with .wav
            ground_truth[audio_id + ".wav"] = text.lower()

print(f"[INFO] Loaded {len(ground_truth)} transcript entries.")

# --------------------------
# Process WAV files
# --------------------------
hypotheses = []
references = []

wav_files = [f for f in os.listdir(wav_folder) if f.endswith(".wav")]
print(f"[INFO] Found {len(wav_files)} WAV files.")

for file in wav_files:
    wav_path = os.path.join(wav_folder, file)

    wf = wave.open(wav_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())

    result_text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            result_text += " " + res.get("text", "")

    # Final result
    final_res = json.loads(rec.FinalResult())
    result_text += " " + final_res.get("text", "")

    wf.close()

    result_text = result_text.strip()
    print(f"[INFO] File: {file} → {result_text}")

    # Collect for WER
    if file in ground_truth:
        references.append(ground_truth[file])
        hypotheses.append(result_text)
    else:
        print(f"⚠️ Warning: No transcript found for {file}")

# --------------------------
# Compute WER
# --------------------------
if references:
    error = wer(references, hypotheses)
    print("\n✅ Word Error Rate (WER):", error)
else:
    print("\n⚠️ No ground truth labels matched the WAV files!")
