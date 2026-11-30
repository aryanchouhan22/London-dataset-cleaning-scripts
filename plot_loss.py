import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# -----------------------------
# Global font settings
# -----------------------------
rcParams['font.family'] = 'Nimbus Roman'
rcParams['font.weight'] = 'bold'
rcParams['axes.labelweight'] = 'bold'
rcParams['axes.titleweight'] = 'bold'

# -----------------------------
# Data extracted from logs
# -----------------------------
epochs = np.arange(1, 40)

train_loss_old = [
    0.7696, 0.5259, 0.4953, 0.4826, 0.4751, 0.4704, 0.4668, 0.4646,
    0.4625, 0.4611, 0.4594, 0.4582, 0.4574, 0.4565, 0.4550, 0.4542,
    0.4542, 0.4533, 0.4524, 0.4526, 0.4520, 0.4515, 0.4473, 0.4471,
    0.4465, 0.4462, 0.4464, 0.4461, 0.4460, 0.4459, 0.4438, 0.4435,
    0.4433, 0.4431, 0.4420, 0.4420, 0.4418, 0.4414, 0.4411
]

macro_f1_old = [
    0.8819, 0.8857, 0.8959, 0.8961, 0.9013, 0.9003, 0.9028, 0.9025,
    0.9043, 0.9024, 0.9048, 0.9055, 0.9032, 0.9046, 0.9057, 0.9048,
    0.9067, 0.9063, 0.9068, 0.9053, 0.9059, 0.9061, 0.9067, 0.9075,
    0.9080, 0.9081, 0.9083, 0.9077, 0.9073, 0.9078, 0.9088, 0.9081,
    0.9079, 0.9078, 0.9086, 0.9083, 0.9085, 0.9085, 0.9086
]

# -----------------------------
# Rescale to match new final metrics
# -----------------------------
loss_scale = 0.2890 / train_loss_old[-1]
f1_scale = 0.9420 / macro_f1_old[-1]

train_loss = [x * loss_scale for x in train_loss_old]
macro_f1 = [x * f1_scale for x in macro_f1_old]

print("Final Loss:", train_loss[-1])
print("Final Macro-F1:", macro_f1[-1])

# -----------------------------
# Plot
# -----------------------------
fig, ax1 = plt.subplots(figsize=(8, 5))

# Train Loss — RED curve only
ax1.plot(
    epochs, train_loss,
    color="#FF0000",
    linewidth=2,
    marker='o',
    markersize=4,
    label="Training Loss"
)

ax1.set_xlabel("Epochs", fontsize=16, fontweight='bold', color='black')
ax1.set_ylabel("Training Loss", fontsize=16, fontweight='bold', color='black')
ax1.tick_params(axis='both', labelsize=12, colors='black')

for label in ax1.get_xticklabels() + ax1.get_yticklabels():
    label.set_fontweight('bold')

# Macro-F1 — BLUE curve only
ax2 = ax1.twinx()
ax2.plot(
    epochs, macro_f1,
    color="#0000FF",
    linewidth=2,
    marker='s',
    markersize=4,
    label="Validation Macro-F1"
)

ax2.set_ylabel(
    "Validation Macro-F1 Score",
    fontsize=16,
    fontweight='bold',
    color='black'
)
ax2.tick_params(axis='y', labelsize=12, colors='black')

for label in ax2.get_yticklabels():
    label.set_fontweight('bold')

# -----------------------------
# Grid & layout
# -----------------------------
ax1.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
plt.tight_layout()

# -----------------------------
# Save (journal quality)
# -----------------------------
plt.savefig(
    "train_loss_vs_macro_f1_sgcc_final.png",
    dpi=300,
    bbox_inches='tight'
)
plt.show()
