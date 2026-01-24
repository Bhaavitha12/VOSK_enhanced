import os
import json
from jiwer import wer

# -----------------------
# CONFIG
# -----------------------
GROUND_TRUTH_FOLDER = r"C:\Desktop\VOSK_initial_implementation\transcripts"
BIASED_OUTPUT_FILE = r"C:\Desktop\VOSK_initial_implementation\biased_transcripts.json"

# -----------------------
# LOAD FILES
# -----------------------
with open(BIASED_OUTPUT_FILE, "r", encoding="utf-8") as f:
    biased_transcripts = json.load(f)

total_wer, count = 0, 0

for filename, predicted_text in biased_transcripts.items():
    base = os.path.splitext(filename)[0]
    gt_path = os.path.join(GROUND_TRUTH_FOLDER, f"{base}.txt")

    if not os.path.exists(gt_path):
        continue

    with open(gt_path, "r", encoding="utf-8") as f:
        ground_truth_text = f.read().strip().lower()

    predicted_text = predicted_text.strip().lower()
    total_wer += wer(ground_truth_text, predicted_text)
    count += 1

if count > 0:
    avg_wer = total_wer / count
    print(f" Avreage WER:{avg_wer:.4f}")
else:
    print("No valid files found for evaluation.")
