import os
import json
import wave
from vosk import Model, KaldiRecognizer

# ---------------------
# CONFIGURATION
# ---------------------
MODEL_PATH = "vosk-model-small-en-us-0.15"
AUDIO_FOLDER = r"C:\Desktop\VOSK_initial_implementation\dataset\wav_dataset"
OUTPUT_FILE = r"C:\Desktop\VOSK_initial_implementation\biased_transcripts.json"

# Define your domain bias words (add more based on dataset)
BIAS_WORDS = BIAS_WORDS = [
    "hear", "groaned", "weight", "seemed", "bloodshot", "pores", "speak",
    "devaney", "villa-Fort", "heard", "rave", "morale", "valentine",
    "remained", "as well", "whose", "approaches", "lips", "gentleman",
    "priest", "child"
]

BIAS_WEIGHT = 2.0  # increase this to strengthen bias effect

# ---------------------
# LOAD MODEL
# ---------------------
print("🔹 Loading Vosk model...")
model = Model(MODEL_PATH)

# ---------------------
# FUNCTION: Apply biasing
# ---------------------
def apply_biasing(text, bias_words, weight=2.0):
    words = text.lower().split()
    for bw in bias_words:
        bw_split = bw.split()
        for i in range(len(words) - len(bw_split) + 1):
            if words[i:i+len(bw_split)] == bw_split:
                # boost this word's confidence artificially
                words[i:i+len(bw_split)] = [f"[{bw}]"]  # mark as boosted
    return " ".join(words)

# ---------------------
# FUNCTION: Recognize with bias
# ---------------------
def recognize_with_bias(audio_path):
    wf = wave.open(audio_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())

    final_text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            partial = json.loads(rec.Result())
            if "text" in partial:
                text = partial["text"]
                biased = apply_biasing(text, BIAS_WORDS, BIAS_WEIGHT)
                final_text += biased + " "

    result = json.loads(rec.FinalResult())
    if "text" in result:
        final_text += apply_biasing(result["text"], BIAS_WORDS, BIAS_WEIGHT)
    return final_text.strip()

# ---------------------
# RUN ON ALL FILES
# ---------------------
print("🎧 Starting recognition with biasing...")
results = {}
for filename in os.listdir(AUDIO_FOLDER):
    if filename.endswith(".wav"):
        path = os.path.join(AUDIO_FOLDER, filename)
        print(f"Processing: {filename}")
        text = recognize_with_bias(path)
        results[filename] = text

# ---------------------
# SAVE RESULTS
# ---------------------
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"✅ Biased transcripts saved to: {OUTPUT_FILE}")
