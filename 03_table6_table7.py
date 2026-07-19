import numpy as np, json, time, os
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
from scipy.stats import ttest_rel
import xgboost as xgb

RESULTS_DIR = '/home/claude/eeg_project/results'
DATA_DIR = '/home/claude/eeg_project/data'
RNG = 42

X_time = np.load(f'{DATA_DIR}/X_time.npy')
X_freq = np.load(f'{DATA_DIR}/X_freq.npy')
X_wave = np.load(f'{DATA_DIR}/X_wave.npy')
y_bin = np.load(f'{DATA_DIR}/y_binary.npy')
y_multi = np.load(f'{DATA_DIR}/y_multiclass.npy')
X_full = np.hstack([X_time, X_freq, X_wave])

def specificity_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp + 1e-12)

def make_mlp():
    return MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                          max_iter=120, early_stopping=True, n_iter_no_change=6,
                          random_state=RNG)

# ============================================================
# Re-derive per-fold BINARY accuracies (fast metric only, for Table 7)
# ============================================================
print("=== Recomputing per-fold binary accuracies for significance testing ===")
t0 = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
fold_accuracies = {}
model_fns = {
    'Logistic Regression': lambda: LogisticRegression(max_iter=500, random_state=RNG),
    'Random Forest': lambda: RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RNG),
    'XGBoost': lambda: xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                          eval_metric='logloss', n_jobs=-1, random_state=RNG, verbosity=0),
    'MLP (Proposed backbone)': make_mlp,
}
for name, fn in model_fns.items():
    accs = []
    for tr, te in skf.split(X_full, y_bin):
        m = fn()
        m.fit(X_full[tr], y_bin[tr])
        accs.append(accuracy_score(y_bin[te], m.predict(X_full[te])))
    fold_accuracies[name] = accs
    print(f"  {name:28s} acc_folds={[round(a,4) for a in accs]}  ({time.time()-t0:.0f}s)")

# SVM subsample (same subsample scheme as Table 4)
rng = np.random.RandomState(RNG)
idx_pos = np.where(y_bin == 1)[0]; idx_neg = np.where(y_bin == 0)[0]
sub_pos = rng.choice(idx_pos, size=min(600, len(idx_pos)), replace=False)
sub_neg = rng.choice(idx_neg, size=min(2400, len(idx_neg)), replace=False)
sub_idx = np.concatenate([sub_pos, sub_neg])
Xs, ys = X_full[sub_idx], y_bin[sub_idx]
accs = []
for tr, te in skf.split(Xs, ys):
    m = SVC(kernel='rbf', C=2.0, gamma='scale', probability=False, random_state=RNG)
    m.fit(Xs[tr], ys[tr])
    accs.append(accuracy_score(ys[te], m.predict(Xs[te])))
fold_accuracies['SVM (RBF, n=3000 subsample)'] = accs
print(f"  {'SVM (RBF, subsample)':28s} acc_folds={[round(a,4) for a in accs]}  ({time.time()-t0:.0f}s)")

with open(f'{RESULTS_DIR}/binary_fold_accuracies.json', 'w') as f:
    json.dump(fold_accuracies, f, indent=2)
print("Binary fold-accuracy recompute done: %.0fs\n" % (time.time() - t0))

# ============================================================
# TABLE 7: significance (proposed = XGBoost fused vs each baseline)
# ============================================================
proposed_accs = np.array(fold_accuracies['XGBoost'])
table7 = {}
for name, accs in fold_accuracies.items():
    if name == 'XGBoost':
        continue
    accs = np.array(accs)
    tstat, pval = ttest_rel(proposed_accs, accs)
    table7[name] = dict(mean_diff=float(np.mean(proposed_accs - accs)), t_stat=float(tstat), p_value=float(pval))
    print(f"  Proposed(XGB-fusion) vs {name:28s} mean_diff={np.mean(proposed_accs-accs):+.4f}  t={tstat:.3f}  p={pval:.4g}")
with open(f'{RESULTS_DIR}/table7_significance.json', 'w') as f:
    json.dump(table7, f, indent=2)

# ============================================================
# TABLE 6: 5-class classification (5-fold CV)
# ============================================================
print("\n=== TABLE 6: 5-class classification, 5-fold CV ===")
t0 = time.time()
y_multi0 = y_multi - 1
skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
multi_model_fns = {
    'Logistic Regression': lambda: LogisticRegression(max_iter=500, random_state=RNG),
    'Random Forest': lambda: RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RNG),
    'MLP (Neural baseline)': make_mlp,
    'XGBoost (Proposed fusion)': lambda: xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                   eval_metric='mlogloss', n_jobs=-1, random_state=RNG, verbosity=0),
}
table6 = {}
multiclass_fold_accs = {}
for name, fn in multi_model_fns.items():
    accs, precs, recs, f1s, aucs = [], [], [], [], []
    for tr, te in skf5.split(X_full, y_multi0):
        m = fn()
        m.fit(X_full[tr], y_multi0[tr])
        pred = m.predict(X_full[te])
        accs.append(accuracy_score(y_multi0[te], pred))
        precs.append(precision_score(y_multi0[te], pred, average='macro', zero_division=0))
        recs.append(recall_score(y_multi0[te], pred, average='macro', zero_division=0))
        f1s.append(f1_score(y_multi0[te], pred, average='macro', zero_division=0))
        if hasattr(m, 'predict_proba'):
            proba = m.predict_proba(X_full[te])
            try:
                aucs.append(roc_auc_score(label_binarize(y_multi0[te], classes=[0,1,2,3,4]), proba,
                                           average='macro', multi_class='ovr'))
            except Exception:
                pass
    table6[name] = dict(accuracy=(np.mean(accs), np.std(accs)),
                         precision_macro=(np.mean(precs), np.std(precs)),
                         recall_macro=(np.mean(recs), np.std(recs)),
                         f1_macro=(np.mean(f1s), np.std(f1s)),
                         auc_macro=(np.mean(aucs) if aucs else None, np.std(aucs) if aucs else None))
    multiclass_fold_accs[name] = accs
    print(f"  {name:26s} acc={np.mean(accs):.4f}+-{np.std(accs):.4f}  f1_macro={np.mean(f1s):.4f}  ({time.time()-t0:.0f}s elapsed)")

with open(f'{RESULTS_DIR}/table6_multiclass.json', 'w') as f:
    json.dump(table6, f, indent=2, default=float)
with open(f'{RESULTS_DIR}/multiclass_fold_accuracies.json', 'w') as f:
    json.dump(multiclass_fold_accs, f, indent=2)
print("Table 6 total time: %.0fs" % (time.time() - t0))
print("\nALL DONE.")
