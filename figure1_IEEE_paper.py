import os
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np

# ==========================================
# 1. SETUP CANVAS & TIME AXIS
# ==========================================
fig, ax = plt.subplots(figsize=(13, 10))
t = np.linspace(0, 10, 1000)
t_start, t_end = 4.0, 7.0

# ==========================================
# 2. PREDICTOR FEATURE CONFIGURATION
# ==========================================
# Format: (Feature Name, Time Position, Organ Category, PNG Filename)
predictors = [
    # Brain Group
    ("stage_3", 1.8, "Brain", "brain.png"),
    ("stage_5", 2.6, "Brain", "brain.png"),
    ("Sleep depth (CAISR P(N3))", 3.2, "Brain", "brain.png"),
    ("arousal_history", 7.8, "Brain", "brain.png"),
    
    # Heart Group
    ("hrv", 2.2, "Heart", "heart.png"),
    ("heart_rate", 8.2, "Heart", "heart.png"),
    
    # Vascular Group
    ("spo2_baseline", 8.8, "Vascular", "vascular.png"),
    
    # Muscle Group
    ("chin_emg", 3.6, "Muscle", "muscle.png"),
    ("limb_history", 5.8, "Muscle", "muscle.png"),
    
    # Context & History Group (No icon)
    ("time_of_night", 0.5, "History", None),
    ("long_term", 1.0, "History", None),
    ("short_term", 1.4, "History", None),
    ("apnea_history_both", 2.0, "History", None),
    ("full_model", 5.0, "History", None)
]

num_tracks = len(predictors)
y_positions = np.linspace(num_tracks, 1, num_tracks)
group_bounds = {}

# ==========================================
# 3. DRAW SIGNAL TRACKS & MARKERS
# ==========================================
for ((name, x_pos, group, img_file), y_pos) in zip(predictors, y_positions):
    # Track grouping bounds for side brackets
    if group not in group_bounds:
        group_bounds[group] = [y_pos, y_pos, img_file]
    else:
        group_bounds[group][1] = y_pos

    # Horizontal timeline channel
    ax.plot([0, 10], [y_pos, y_pos], color="black", lw=1, zorder=1)
    
    # Predictor 'X' event marker
    ax.scatter([x_pos], [y_pos], marker="x", color="black", s=90, linewidths=2.5, zorder=3)
    
    # Predictor label above marker
    ax.text(x_pos, y_pos + 0.18, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

# ==========================================
# 4. DRAW BRACKETS & OVERLAY PNG ICONS
# ==========================================
for group, (y_max, y_min, img_file) in group_bounds.items():
    y_center = (y_max + y_min) / 2
    bracket_h = (y_max - y_min) / 2 + 0.25
    
    # Draw bracket line path
    x_bracket = -0.2
    x_back = -0.35
    ax.plot([x_bracket, x_back, x_back, x_bracket], 
            [y_center + bracket_h, y_center + bracket_h, y_center - bracket_h, y_center - bracket_h], 
            color="black", lw=1.5, zorder=2)
    
    # Overlay PNG image if available
    icon_placed = False
    if img_file:
        try:
            img = plt.imread(img_file)
            imagebox = OffsetImage(img, zoom=0.08)  # Adjust zoom to resize icons
            ab = AnnotationBbox(imagebox, (-0.75, y_center), frameon=False)
            ax.add_artist(ab)
            icon_placed = True
        except FileNotFoundError:
            pass  # Fall back to text label if PNG is missing
            
    if not icon_placed:
        ax.text(-0.75, y_center, group, fontsize=10, fontweight="bold", ha="right", va="center")

# ==========================================
# 5. DRAW ABD + THO RESPIRATORY WAVEFORM
# ==========================================
resp = np.sin(2 * np.pi * 0.5 * t)
apnea_mask = (t >= t_start) & (t <= t_end)
resp[apnea_mask] *= 0.10  # Signal flattening during apnea event

y_wave_offset = -0.5
resp_scaled = resp * 0.35 + y_wave_offset

# Plot breathing trace: normal (black) and apnea event (red)
ax.plot(t[t < t_start], resp_scaled[t < t_start], color="black", lw=2)
ax.plot(t[apnea_mask], resp_scaled[apnea_mask], color="red", lw=2)
ax.plot(t[t > t_end], resp_scaled[t > t_end], color="black", lw=2)

ax.text(-0.75, y_wave_offset, "ABD + THO", fontsize=11, fontweight="bold", ha="right", va="center")

# ==========================================
# 6. DRAW RED EVENT BOUNDARIES & FORMAT
# ==========================================
ax.axvline(x=t_start, color="red", linestyle="--", lw=1.8, zorder=2)
ax.axvline(x=t_end, color="red", linestyle="--", lw=1.8, zorder=2)

ax.set_xlim(-1.4, 10)
ax.set_ylim(-1.2, num_tracks + 1)
plt.title("Figure 1. Illustration of the apnea prediction framework", fontsize=14, pad=20, fontweight="bold")
plt.axis("off")
plt.tight_layout()

# Save publication figure safely to your Desktop
output_path = os.path.expanduser("~/Desktop/Figure1_Apnea_Framework.pdf")
plt.savefig(output_path, format="pdf", bbox_inches="tight", dpi=300)
print(f"Successfully saved figure to: {output_path}")

plt.show()