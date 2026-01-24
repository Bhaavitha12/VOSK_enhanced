import os
import wave
import json
from vosk import Model, KaldiRecognizer
from jiwer import wer
import difflib

# -----------------------------
# CONFIGURATION
# -----------------------------
model_path = r"C:\Desktop\VOSK_initial_implementation\vosk-model-small-en-us-0.15"
wav_folder = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"
transcript_file = r"C:\Desktop\VOSK_initial_implementation\dataset\84-121123.trans.txt"
output_file = r"C:\Desktop\VOSK_initial_implementation\error_analysis.json"

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading model...")
model = Model(model_path)

# -----------------------------
# LOAD GROUND TRUTH
# -----------------------------
ground_truth = {}
with open(transcript_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            audio_id, text = parts
            ground_truth[audio_id + ".wav"] = text.lower()

print(f"[INFO] Loaded {len(ground_truth)} transcript entries.")

# -----------------------------
# ERROR ANALYSIS FUNCTION
# -----------------------------
def analyze_errors(ref, hyp):
    ref_words = ref.split()
    hyp_words = hyp.split()
    s = difflib.SequenceMatcher(None, ref_words, hyp_words)
    substitutions = deletions = insertions = 0

    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == "equal":
            continue  # skip correct words
        elif tag == "replace":
            substitutions += max(i2-i1, j2-j1)
        elif tag == "delete":
            deletions += i2 - i1
        elif tag == "insert":
            insertions += j2 - j1

    return substitutions, deletions, insertions

# -----------------------------
# PROCESS AUDIO FILES
# -----------------------------
hypotheses = []
references = []
error_results = {}

wav_files = [f for f in os.listdir(wav_folder) if f.endswith(".wav")]
print(f"[INFO] Found {len(wav_files)} WAV files.\n")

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
    final_res = json.loads(rec.FinalResult())
    result_text += " " + final_res.get("text", "")
    wf.close()

    result_text = result_text.strip()
    print(f"[INFO] File: {file}")
    print("Hypothesis:", result_text)

    if file in ground_truth:
        ref_text = ground_truth[file]
        references.append(ref_text)
        hypotheses.append(result_text)

        subs, dels, ins = analyze_errors(ref_text, result_text)

        # Store results
        error_results[file] = {
            "reference": ref_text,
            "hypothesis": result_text,
            "substitutions": subs,
            "deletions": dels,
            "insertions": ins
        }

        print(f"Substitutions: {subs}, Deletions: {dels}, Insertions: {ins}")

    else:
        print(f"⚠️ Warning: No transcript found for {file}")

    print("-" * 60)

# -----------------------------
# SAVE ERROR ANALYSIS TO JSON
# -----------------------------
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(error_results, f, indent=4, ensure_ascii=False)

print(f"\n✅ Error analysis saved to {output_file}")

# -----------------------------
# COMPUTE WER
# -----------------------------
if references:
    total_wer = wer(references, hypotheses)
    print("\nOverall Word Error Rate (WER):", total_wer)
else:
    print("\nNo ground truth labels matched the WAV files!")
