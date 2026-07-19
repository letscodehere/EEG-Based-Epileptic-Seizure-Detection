import json

RESULTS_DIR = '/home/claude/eeg_project/results'

def pct(x, d=2):
    return f"{x*100:.{d}f}"

def load(name):
    with open(f'{RESULTS_DIR}/{name}') as f:
        return json.load(f)

t4 = load('table4_binary_comparison.json')
t5 = load('table5_ablation.json')
t6 = load('table6_multiclass.json')
t7 = load('table7_significance.json')
fi = load('feature_importance_top15.json')

out = {}

# Table 4
rows = []
order = ['Logistic Regression', 'Random Forest', 'SVM (RBF, n=3000 subsample)', 'MLP (Proposed backbone)', 'XGBoost']
label_map = {'XGBoost': 'XGBoost (Proposed MVFF-XGB)'}
for name in order:
    d = t4[name]
    rows.append([
        label_map.get(name, name),
        f"{pct(d['accuracy'][0])} \u00b1 {pct(d['accuracy'][1])}",
        f"{pct(d['precision'][0])} \u00b1 {pct(d['precision'][1])}",
        f"{pct(d['recall'][0])} \u00b1 {pct(d['recall'][1])}",
        f"{pct(d['f1'][0])} \u00b1 {pct(d['f1'][1])}",
        f"{pct(d['specificity'][0])} \u00b1 {pct(d['specificity'][1])}",
        f"{d['auc'][0]:.4f} \u00b1 {d['auc'][1]:.4f}",
    ])
out['table4'] = rows

# Table 5
rows = []
order5 = ['Time', 'Freq', 'Wave', 'Time+Freq', 'Time+Wave', 'Freq+Wave', 'Time+Freq+Wave (Proposed)']
name_map5 = {'Time': 'Time only', 'Freq': 'Frequency only', 'Wave': 'Time-frequency (wavelet) only',
             'Time+Freq': 'Time + Frequency', 'Time+Wave': 'Time + Wavelet', 'Freq+Wave': 'Frequency + Wavelet',
             'Time+Freq+Wave (Proposed)': 'Time + Frequency + Wavelet (Proposed MVFF)'}
for name in order5:
    d = t5[name]
    rows.append([
        name_map5[name],
        f"{pct(d['accuracy'][0])} \u00b1 {pct(d['accuracy'][1])}",
        f"{pct(d['f1'][0])} \u00b1 {pct(d['f1'][1])}",
        f"{d['auc'][0]:.4f} \u00b1 {d['auc'][1]:.4f}",
    ])
out['table5'] = rows

# Table 6
rows = []
order6 = ['Logistic Regression', 'MLP (Neural baseline)', 'Random Forest', 'XGBoost (Proposed fusion)']
label_map6 = {'XGBoost (Proposed fusion)': 'XGBoost (Proposed MVFF-XGB)'}
for name in order6:
    d = t6[name]
    rows.append([
        label_map6.get(name, name),
        f"{pct(d['accuracy'][0])} \u00b1 {pct(d['accuracy'][1])}",
        f"{pct(d['precision_macro'][0])} \u00b1 {pct(d['precision_macro'][1])}",
        f"{pct(d['recall_macro'][0])} \u00b1 {pct(d['recall_macro'][1])}",
        f"{pct(d['f1_macro'][0])} \u00b1 {pct(d['f1_macro'][1])}",
        f"{d['auc_macro'][0]:.4f} \u00b1 {d['auc_macro'][1]:.4f}",
    ])
out['table6'] = rows

# Table 7
rows = []
sig_order = ['Logistic Regression', 'SVM (RBF, n=3000 subsample)', 'MLP (Proposed backbone)', 'Random Forest']
for name in sig_order:
    d = t7[name]
    sig = 'Yes (p<0.05)' if d['p_value'] < 0.05 else 'No (p\u22650.05)'
    rows.append([name, f"{d['mean_diff']*100:+.2f}", f"{d['t_stat']:.3f}", f"{d['p_value']:.4f}", sig])
out['table7'] = rows

# Feature importance top 10 (for table / discussion)
out['top_features'] = fi[:10]

with open('/home/claude/eeg_project/results/paper_tables.json', 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(json.dumps(out, indent=1, ensure_ascii=False))
