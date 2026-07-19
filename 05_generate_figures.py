import numpy as np, json, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.signal import welch
import pywt

DATA_DIR = '/home/claude/eeg_project/data'
RESULTS_DIR = '/home/claude/eeg_project/results'
FIG_DIR = '/home/claude/eeg_project/figures'
import os
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'figure.dpi': 150})
FS = 173.61
CLASS_LABELS = {1: 'Seizure (Ictal)', 2: 'Tumor Area', 3: 'Healthy Area (Tumor pt.)',
                4: 'Eyes Closed', 5: 'Eyes Open'}
COLORS = {1: '#d62728', 2: '#ff7f0e', 3: '#9467bd', 4: '#1f77b4', 5: '#2ca02c'}

df = pd.read_csv(f'{DATA_DIR}/dataset.csv')
X_raw = df.loc[:, 'X1':'X178'].values.astype(np.float64)
y = df['y'].values.astype(int)

# =====================================================================
# FIGURE 1: Proposed MVFN architecture (schematic diagram)
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.axis('off')
ax.set_xlim(0, 11); ax.set_ylim(0, 6.5)

def box(x, y, w, h, text, fc='#e8f0fe', ec='#1a73e8', fontsize=9.5):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                        linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize, wrap=True)

def arrow(x1, y1, x2, y2):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                         linewidth=1.3, color='#444444')
    ax.add_patch(a)

box(0.3, 5.2, 2.1, 0.9, 'Raw EEG segment\n(178 samples, 1 s)', fc='#fce8e6', ec='#c5221f', fontsize=9.5)

arrow(2.4, 5.65, 3.0, 4.9); arrow(2.4, 5.65, 3.0, 3.1); arrow(2.4, 5.65, 3.0, 1.3)

box(3.0, 4.4, 2.5, 1.0, 'View 1: Time domain\n(standardized raw signal)', fc='#e8f0fe')
box(3.0, 2.6, 2.5, 1.0, 'View 2: Frequency domain\n(Welch PSD band powers,\nspectral entropy, SEF95)', fc='#e6f4ea')
box(3.0, 0.8, 2.5, 1.0, 'View 3: Time-frequency\n(DWT db4, L4 sub-band\nenergy & entropy)', fc='#fef7e0')

box(6.0, 4.4, 2.1, 1.0, 'Branch encoder 1\n(178-d)', fc='#e8f0fe')
box(6.0, 2.6, 2.1, 1.0, 'Branch encoder 2\n(10-d)', fc='#e6f4ea')
box(6.0, 0.8, 2.1, 1.0, 'Branch encoder 3\n(15-d)', fc='#fef7e0')
arrow(5.5, 4.9, 6.0, 4.9); arrow(5.5, 3.1, 6.0, 3.1); arrow(5.5, 1.3, 6.0, 1.3)

box(8.5, 2.6, 2.2, 1.6, 'Feature-level fusion\n(concatenation, 203-d)\n+ Gradient-boosted\nclassifier head', fc='#f3e8fd', ec='#8430ce', fontsize=9.5)
arrow(8.1, 4.9, 8.5, 3.7); arrow(8.1, 3.1, 8.5, 3.4); arrow(8.1, 1.3, 8.5, 3.1)

box(8.7, 0.6, 1.8, 1.0, 'Output:\nSeizure / Non-seizure\n(or 5-class state)', fc='#fce8e6', ec='#c5221f', fontsize=9.5)
arrow(9.5, 2.6, 9.5, 1.6)

ax.set_title('Proposed Multi-View Fusion Framework (MVFF) for EEG-based Seizure Detection', fontsize=12.5, pad=12)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig01_architecture.png', bbox_inches='tight')
plt.close()
print('Fig 1 done')

# =====================================================================
# FIGURE 2: Representative raw EEG signal per class
# =====================================================================
fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
t_axis = np.arange(178) / FS
for i, cls in enumerate([1, 2, 3, 4, 5]):
    idx = np.where(y == cls)[0][0]
    axes[i].plot(t_axis, X_raw[idx], color=COLORS[cls], linewidth=0.9)
    axes[i].set_ylabel('Amplitude (\u00b5V)', fontsize=9)
    axes[i].set_title(f'Class {cls}: {CLASS_LABELS[cls]}', fontsize=10, loc='left')
    axes[i].grid(alpha=0.25)
axes[-1].set_xlabel('Time (s)')
plt.suptitle('Representative Raw EEG Segments per Class', fontsize=13, y=1.0)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig02_raw_signals.png', bbox_inches='tight')
plt.close()
print('Fig 2 done')

# =====================================================================
# FIGURE 3: Average PSD per class
# =====================================================================
fig, ax = plt.subplots(figsize=(8.5, 5.5))
for cls in [1, 2, 3, 4, 5]:
    rows = X_raw[y == cls][:300]
    psds = []
    for r in rows:
        f_, p_ = welch(r, fs=FS, nperseg=128)
        psds.append(p_)
    mean_psd = np.mean(psds, axis=0)
    ax.plot(f_, mean_psd, label=f'Class {cls}: {CLASS_LABELS[cls]}', color=COLORS[cls], linewidth=1.6)
ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Power Spectral Density')
ax.set_xlim(0, 60)
ax.set_yscale('log')
ax.set_title('Mean Power Spectral Density by Class (n=300 segments/class)')
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig03_psd_per_class.png', bbox_inches='tight')
plt.close()
print('Fig 3 done')

# =====================================================================
# FIGURE 4: Wavelet decomposition example (seizure vs non-seizure)
# =====================================================================
idx_seiz = np.where(y == 1)[0][0]
idx_nonseiz = np.where(y == 5)[0][0]
fig, axes = plt.subplots(2, 5, figsize=(14, 5.5))
for row, (idx, label) in enumerate([(idx_seiz, 'Seizure (Class 1)'), (idx_nonseiz, 'Non-seizure, eyes open (Class 5)')]):
    sig = X_raw[idx]
    coeffs = pywt.wavedec(sig, 'db4', level=4)
    names = ['cA4', 'cD4', 'cD3', 'cD2', 'cD1']
    axes[row, 0].plot(sig, color='black', linewidth=0.8)
    axes[row, 0].set_title(f'{label}\nRaw signal', fontsize=9)
    for c in range(4):
        axes[row, c+1].plot(coeffs[c+1] if c > 0 else coeffs[0], linewidth=0.8,
                             color=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd'][c])
        axes[row, c+1].set_title(names[c] if c>0 else names[0], fontsize=9)
plt.suptitle('4-Level Discrete Wavelet Decomposition (db4): Seizure vs Non-seizure Segment', fontsize=12.5)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig04_wavelet_decomp.png', bbox_inches='tight')
plt.close()
print('Fig 4 done')

# =====================================================================
# FIGURE 5: Relative band-power comparison across classes
# =====================================================================
BANDS = {'delta': (0.5,4), 'theta': (4,8), 'alpha': (8,13), 'beta': (13,30), 'gamma': (30,60)}
band_means = {cls: [] for cls in [1,2,3,4,5]}
for cls in [1,2,3,4,5]:
    rows = X_raw[y == cls][:300]
    rel_powers = []
    for r in rows:
        f_, p_ = welch(r, fs=FS, nperseg=128)
        total = np.trapezoid(p_, f_) + 1e-12
        rp = []
        for lo, hi in BANDS.values():
            mask = (f_ >= lo) & (f_ < hi)
            bp = np.trapezoid(p_[mask], f_[mask]) if mask.sum() > 1 else 0
            rp.append(bp/total)
        rel_powers.append(rp)
    band_means[cls] = np.mean(rel_powers, axis=0)

fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(BANDS)); width = 0.15
for i, cls in enumerate([1,2,3,4,5]):
    ax.bar(x + i*width, band_means[cls], width, label=f'Class {cls}', color=COLORS[cls])
ax.set_xticks(x + 2*width); ax.set_xticklabels(list(BANDS.keys()))
ax.set_ylabel('Relative band power'); ax.set_title('Relative EEG Band Power by Class')
ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig05_bandpower_comparison.png', bbox_inches='tight')
plt.close()
print('Fig 5 done')

# =====================================================================
# FIGURE 6: MLP training loss curve
# =====================================================================
loss_curve = np.load(f'{RESULTS_DIR}/mlp_loss_curve.npy')
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(loss_curve, color='#1a73e8', linewidth=1.8)
ax.set_xlabel('Training epoch'); ax.set_ylabel('Training loss (log-loss)')
ax.set_title('MLP Fusion-Head Training Loss Curve (Binary Task)')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig06_training_curve.png', bbox_inches='tight')
plt.close()
print('Fig 6 done')

# =====================================================================
# FIGURE 7: Confusion matrices (binary + multiclass)
# =====================================================================
cm_bin = np.load(f'{RESULTS_DIR}/cm_binary.npy')
cm_multi = np.load(f'{RESULTS_DIR}/cm_multiclass.npy')
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
im0 = axes[0].imshow(cm_bin, cmap='Blues')
axes[0].set_xticks([0,1]); axes[0].set_yticks([0,1])
axes[0].set_xticklabels(['Non-seizure','Seizure']); axes[0].set_yticklabels(['Non-seizure','Seizure'])
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, cm_bin[i,j], ha='center', va='center',
                     color='white' if cm_bin[i,j] > cm_bin.max()/2 else 'black', fontsize=13)
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual'); axes[0].set_title('(a) Binary Task (Proposed MVFF-XGB)')

im1 = axes[1].imshow(cm_multi, cmap='Purples')
labs = [f'C{i}' for i in [1,2,3,4,5]]
axes[1].set_xticks(range(5)); axes[1].set_yticks(range(5))
axes[1].set_xticklabels(labs); axes[1].set_yticklabels(labs)
for i in range(5):
    for j in range(5):
        axes[1].text(j, i, cm_multi[i,j], ha='center', va='center',
                     color='white' if cm_multi[i,j] > cm_multi.max()/2 else 'black', fontsize=10)
axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Actual'); axes[1].set_title('(b) 5-Class Task (Proposed MVFF-XGB)')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig07_confusion_matrices.png', bbox_inches='tight')
plt.close()
print('Fig 7 done')

# =====================================================================
# FIGURE 8: ROC curves comparison (binary)
# =====================================================================
with open(f'{RESULTS_DIR}/roc_data.json') as f:
    roc_data = json.load(f)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
colors_roc = {'Logistic Regression':'#999999', 'Random Forest':'#2ca02c',
              'XGBoost (Proposed)':'#d62728', 'SVM (RBF)':'#1f77b4'}
for name, d in roc_data.items():
    ax.plot(d['fpr'], d['tpr'], label=f"{name} (AUC={d['auc']:.4f})",
            color=colors_roc.get(name,'black'), linewidth=2.2 if 'Proposed' in name else 1.4)
ax.plot([0,1],[0,1],'k--', linewidth=0.9, label='Chance')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves: Binary Seizure Detection (Hold-out Test Set)')
ax.legend(fontsize=9, loc='lower right'); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig08_roc_curves.png', bbox_inches='tight')
plt.close()
print('Fig 8 done')

# =====================================================================
# FIGURE 9: Ablation study bar chart
# =====================================================================
with open(f'{RESULTS_DIR}/table5_ablation.json') as f:
    table5 = json.load(f)
views = list(table5.keys())
accs = [table5[v]['accuracy'][0]*100 for v in views]
errs = [table5[v]['accuracy'][1]*100 for v in views]
fig, ax = plt.subplots(figsize=(10, 5.5))
bar_colors = ['#c9daf8']*(len(views)-1) + ['#d62728']
bars = ax.bar(range(len(views)), accs, yerr=errs, capsize=4, color=bar_colors, edgecolor='black', linewidth=0.6)
ax.set_xticks(range(len(views))); ax.set_xticklabels(views, rotation=25, ha='right', fontsize=9)
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(80, 100)
ax.set_title('Ablation: Binary Seizure Detection Accuracy by View Combination (XGBoost, 5-fold CV)')
ax.grid(alpha=0.3, axis='y')
for i, v in enumerate(accs):
    ax.text(i, v + errs[i] + 0.3, f'{v:.2f}', ha='center', fontsize=8.5)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig09_ablation.png', bbox_inches='tight')
plt.close()
print('Fig 9 done')

# =====================================================================
# FIGURE 10: Model comparison grouped bar chart (binary)
# =====================================================================
with open(f'{RESULTS_DIR}/table4_binary_comparison.json') as f:
    table4 = json.load(f)
models_order = list(table4.keys())
metrics = ['accuracy', 'f1', 'auc']
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(models_order)); width = 0.25
for i, met in enumerate(metrics):
    vals = [table4[m][met][0]*100 for m in models_order]
    errs = [table4[m][met][1]*100 for m in models_order]
    ax.bar(x + i*width, vals, width, yerr=errs, capsize=3, label=met.upper())
ax.set_xticks(x + width); ax.set_xticklabels(models_order, rotation=20, ha='right', fontsize=9)
ax.set_ylabel('Score (%)'); ax.set_ylim(85, 100.5)
ax.set_title('Binary Classification Model Comparison (5-fold CV, mean \u00b1 std)')
ax.legend(); ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig10_model_comparison.png', bbox_inches='tight')
plt.close()
print('Fig 10 done')

print('\nALL 10 FIGURES GENERATED.')
