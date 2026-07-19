import numpy as np, json, time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance
import xgboost as xgb

DATA_DIR = '/home/claude/eeg_project/data'
RESULTS_DIR = '/home/claude/eeg_project/results'
RNG = 42

X_time = np.load(f'{DATA_DIR}/X_time.npy')
X_freq = np.load(f'{DATA_DIR}/X_freq.npy')
X_wave = np.load(f'{DATA_DIR}/X_wave.npy')
y_bin = np.load(f'{DATA_DIR}/y_binary.npy')
y_multi = np.load(f'{DATA_DIR}/y_multiclass.npy') - 1
X_full = np.hstack([X_time, X_freq, X_wave])
with open(f'{DATA_DIR}/freq_feature_names.json') as f:
    freq_names = json.load(f)
with open(f'{DATA_DIR}/wave_feature_names.json') as f:
    wave_names = json.load(f)
feature_names = [f'raw_t{i+1}' for i in range(178)] + freq_names + wave_names

# ---------------- BINARY: hold-out split ----------------
Xtr, Xte, ytr, yte = train_test_split(X_full, y_bin, test_size=0.2, stratify=y_bin, random_state=RNG)

t0 = time.time()
models = {
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=RNG),
    'Random Forest': RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RNG),
    'XGBoost (Proposed)': xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                             eval_metric='logloss', n_jobs=-1, random_state=RNG, verbosity=0),
    'SVM (RBF)': SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=RNG),
}
roc_data = {}
for name, m in models.items():
    if name == 'SVM (RBF)':
        # subsample train for speed, consistent with earlier tables
        rng = np.random.RandomState(RNG)
        idx = rng.choice(len(Xtr), size=3000, replace=False)
        m.fit(Xtr[idx], ytr[idx])
    else:
        m.fit(Xtr, ytr)
    proba = m.predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(yte, proba)
    roc_data[name] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), auc=float(auc(fpr, tpr)))
    print(name, 'AUC=', auc(fpr, tpr), ' t=%.0fs' % (time.time() - t0))

with open(f'{RESULTS_DIR}/roc_data.json', 'w') as f:
    json.dump(roc_data, f)

# Proposed model predictions for confusion matrix (binary)
proposed = models['XGBoost (Proposed)']
pred_bin = proposed.predict(Xte)
cm_bin = confusion_matrix(yte, pred_bin)
np.save(f'{RESULTS_DIR}/cm_binary.npy', cm_bin)
print('Binary confusion matrix:\n', cm_bin)

# ---------------- MLP training curve (binary) ----------------
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=150,
                     early_stopping=False, random_state=RNG)
mlp.fit(Xtr, ytr)
np.save(f'{RESULTS_DIR}/mlp_loss_curve.npy', np.array(mlp.loss_curve_))
print('MLP epochs run:', len(mlp.loss_curve_))

# ---------------- MULTICLASS: hold-out split + confusion matrix ----------------
Xtr5, Xte5, ytr5, yte5 = train_test_split(X_full, y_multi, test_size=0.2, stratify=y_multi, random_state=RNG)
proposed5 = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                               eval_metric='mlogloss', n_jobs=-1, random_state=RNG, verbosity=0)
proposed5.fit(Xtr5, ytr5)
pred5 = proposed5.predict(Xte5)
cm_multi = confusion_matrix(yte5, pred5)
np.save(f'{RESULTS_DIR}/cm_multiclass.npy', cm_multi)
print('Multiclass confusion matrix:\n', cm_multi)

# ---------------- Feature importance (permutation, on proposed binary model) ----------------
t0 = time.time()
perm = permutation_importance(proposed, Xte, yte, n_repeats=5, random_state=RNG, n_jobs=-1)
imp_mean = perm.importances_mean
top_idx = np.argsort(imp_mean)[::-1][:15]
top_features = [(feature_names[i], float(imp_mean[i])) for i in top_idx]
with open(f'{RESULTS_DIR}/feature_importance_top15.json', 'w') as f:
    json.dump(top_features, f, indent=2)
print('Permutation importance done in %.0fs' % (time.time() - t0))
print('Top 5 features:', top_features[:5])

print('\nALL DONE.')
