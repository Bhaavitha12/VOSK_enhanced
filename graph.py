import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------------------
# WER comparison data
# ------------------------------------------
data = {
    "Phase": ["Baseline", "After Correction", "After Bias List"],
    "Model Used": ["VOSK-small", "BART-large", "VOSK-small + Bias"],
    "WER (%)": [11.3, 38.49, 4.87]
}

# Convert to DataFrame for easy display
df = pd.DataFrame(data)

# Print as a table in console
print("\n=== WER Comparison Table ===")
print(df.to_string(index=False))

# ------------------------------------------
# Visualization
# ------------------------------------------
plt.figure(figsize=(8, 5))
bars = plt.bar(df["Phase"], df["WER (%)"], color=["skyblue", "salmon", "limegreen"], edgecolor="black")

# Add labels above bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.5, f"{height}%", ha='center', fontsize=10, fontweight='bold')

# Add titles and labels
plt.title("Comparison of Word Error Rate (WER) Across Different Phases", fontsize=13, fontweight='bold')
plt.xlabel("Phase", fontsize=11)
plt.ylabel("WER (%)", fontsize=11)
plt.ylim(0, max(df["WER (%)"]) + 10)

plt.tight_layout()
plt.show()
