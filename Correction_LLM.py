import os
import wave
import json
import string
from vosk import Model, KaldiRecognizer
from jiwer import wer
from transformers import pipeline

# --------------------------
# Paths
# --------------------------
model_path = r"C:\Desktop\VOSK_initial_implementation\vosk-model-small-en-us-0.15"
wav_folder = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"
transcript_file = r"C:\Desktop\VOSK_initial_implementation\dataset\84-121123.trans.txt"
error_json_file = r"C:\Desktop\VOSK_initial_implementation\error_analysis.json"
corrected_output_file = r"C:\Desktop\VOSK_initial_implementation\corrected_with_LLM.json"

# --------------------------
# Load Vosk ASR model
# --------------------------
print("Loading Vosk model...")
asr_model = Model(model_path)

# --------------------------
# Load ground truth transcripts
# --------------------------
ground_truth = {}
with open(transcript_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            audio_id, text = parts
            ground_truth[audio_id + ".wav"] = text.lower()

print(f"[INFO] Loaded {len(ground_truth)} transcript entries.")

# --------------------------
# Load error analysis JSON
# --------------------------
with open(error_json_file, "r", encoding="utf-8") as f:
    error_data = json.load(f)

# --------------------------
# Initialize ASR correction model
# --------------------------
corrector = pipeline("text2text-generation", model="vennify/t5-base-grammar-correction")

# --------------------------
# Helper: normalize text for WER
# --------------------------
def normalize_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split())
    return text

# --------------------------
# Process WAV files: ASR + targeted context-aware correction
# --------------------------
references = []
corrected_hyps = []
corrected_results = {}

wav_files = [f for f in os.listdir(wav_folder) if f.endswith(".wav")]
print(f"[INFO] Found {len(wav_files)} WAV files.\n")

# -------- Step 1: Run ASR for all files to get full transcripts --------
asr_outputs = {}
for file in wav_files:
    wav_path = os.path.join(wav_folder, file)
    wf = wave.open(wav_path, "rb")
    rec = KaldiRecognizer(asr_model, wf.getframerate())

    result_text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            result_text += " " + res.get("text", "")
    final_res = json.loads(rec.FinalResult())
    result_text += " " + final_res.get("text", "")
    wf.close()

    asr_outputs[file] = result_text.strip()

print("[INFO] Completed ASR for all files.\n")

# -------- Step 2: Apply targeted correction only on lines with errors --------
for file, hyp_text in asr_outputs.items():
    ref_text = ground_truth.get(file, "")
    corrected_text = hyp_text  # by default, keep ASR output

    # Only send to model if there was an error
    if file in error_data:
        corrected_text = corrector(hyp_text, max_length=512, clean_up_tokenization_spaces=True)[0]['generated_text'].strip()

    # Normalize for WER
    ref_norm = normalize_text(ref_text)
    corrected_norm = normalize_text(corrected_text)

    if ref_text:
        references.append(ref_norm)
        corrected_hyps.append(corrected_norm)

    # Save results
    corrected_results[file] = {
        "reference": ref_text,
        "original_hypothesis": hyp_text,
        "corrected_hypothesis": corrected_text
    }

    print(f"[{file}]")
    print("Original :", hyp_text)
    print("Corrected:", corrected_text)
    print("-" * 60)

# -------- Step 3: Save corrected transcripts JSON --------
with open(corrected_output_file, "w", encoding="utf-8") as f:
    json.dump(corrected_results, f, indent=4, ensure_ascii=False)

print(f"\n✅ Corrected targeted transcripts saved to {corrected_output_file}")

# -------- Step 4: Compute WER --------
if references:
    error = wer(references, corrected_hyps)
    print("\n✅ Word Error Rate (WER) after targeted context-aware correction:", error)
else:
    print("\n⚠️ No ground truth labels found for WER computation!")
