import re, math, json, joblib
import numpy as np, pandas as pd
from urllib.parse import urlsplit
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, accuracy_score, precision_score, recall_score, roc_curve, roc_auc_score, precision_recall_curve, confusion_matrix
import matplotlib.pyplot as plt, os
from google.colab import files
import io, zipfile, time, concurrent.futures as cf
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

def extract_features(url):
    features = {}
    parsed = urlsplit(url if '://' in url else 'http://' + url)
    host = parsed.netloc.lower(); path = parsed.path; query = parsed.query
    features['url_length'] = len(url)
    features['hostname_length'] = len(host)
    features['path_length'] = len(path)
    features['num_subdomains'] = host.count('.')
    features['uses_https'] = 1 if parsed.scheme == 'https' else 0
    features['has_ip'] = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host.split(':')[0]) else 0
    features['num_special_chars'] = sum(url.count(c) for c in ['-', '_', '@', '%'])
    features['num_digits'] = sum(c.isdigit() for c in url)
    if len(url) > 0:
        probs = [url.count(c)/len(url) for c in set(url)]
        features['entropy'] = -sum(p * math.log2(p) for p in probs)
    else:
        features['entropy'] = 0
    keywords = ['login', 'verify', 'secure', 'account', 'update', 'signin', 'bank']
    features['keyword_count'] = sum(1 for k in keywords if k in url.lower())
    shorteners = ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly']
    features['is_shortened'] = 1 if any(s in host for s in shorteners) else 0
    features['num_query_params'] = query.count('=')
    features['has_at_symbol'] = 1 if '@' in url else 0
    features['num_dots'] = url.count('.')
    features['tld_length'] = len(host.split('.')[-1]) if '.' in host else 0
    features['has_non_ascii'] = 1 if any(ord(c) > 127 for c in host) else 0
    try:
        host.encode('ascii'); features['is_punycode_needed'] = 0
    except UnicodeEncodeError:
        features['is_punycode_needed'] = 1
    return features


print("Upload ONLY phishrisk_final_bundle_v12.joblib")
up = files.upload()
jl = [f for f in up if f.endswith('.joblib')]
assert jl, "Need the .joblib file - you picked: " + str(list(up))
bundle = joblib.load(jl[0]); model, cols = bundle['model'], bundle['feature_columns']

HDR = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36'}
SECOND = {'co', 'com', 'ac', 'gov', 'org', 'net', 'edu', 'nic'}
def reg(host):
    p = host.split(':')[0].strip('.').split('.')
    if len(p) >= 3 and p[-2] in SECOND and len(p[-1]) == 2: return '.'.join(p[-3:])
    return '.'.join(p[-2:])

# ---- phishing: today's OpenPhish feed ----
r = requests.get('https://openphish.com/feed.txt', headers=HDR, timeout=30)
phish = [u.strip() for u in r.text.splitlines() if u.strip().startswith('http')][:400]
print("phishing URLs:", len(phish))

# ---- legitimate: Tranco ranks 701-2500 (the model was trained on the top 700, so these are new sites) ----
z = zipfile.ZipFile(io.BytesIO(requests.get('https://tranco-list.eu/top-1m.csv.zip', headers=HDR, timeout=120).content))
doms = []
with z.open(z.namelist()[0]) as f:
    for line in f:
        rank, d = line.decode().strip().split(',', 1)
        if 701 <= int(rank) <= 2500: doms.append(d)
def crawl(d):
    out = []
    try:
        base = 'https://' + d + '/'
        h = requests.get(base, headers=HDR, timeout=5)
        if h.status_code != 200 or 'html' not in h.headers.get('Content-Type', '').lower(): return out
        out.append(h.url)
        seen = set(out)
        for a in BeautifulSoup(h.text[:400000], 'html.parser').find_all('a', href=True):
            u = urljoin(h.url, a['href']).split('#')[0]
            if u.startswith('http') and reg(urlsplit(u).netloc) == reg(d) and u not in seen:
                seen.add(u); out.append(u)
            if len(out) >= 4: break
    except Exception:
        pass
    return out
t0 = time.time(); legit = []
with cf.ThreadPoolExecutor(40) as ex:
    for res in ex.map(crawl, doms): legit += res
print(f"legitimate URLs: {len(legit)} from {len(doms)} sites in {time.time()-t0:.0f}s")
import random; random.seed(7)
if len(legit) > 4*len(phish): legit = random.sample(legit, 4*len(phish))   # keep roughly the 4:1 mix the model was trained on
assert len(legit) > 300 and len(phish) > 100, "Not enough data collected - send me the lines printed above"

data = pd.DataFrame({'url': legit + phish, 'label': [0]*len(legit) + [1]*len(phish)})
data['domain_group'] = data['url'].apply(lambda u: reg(urlsplit(u).netloc.lower()))
data = data.drop_duplicates('url').reset_index(drop=True)
X = pd.DataFrame(list(data['url'].apply(extract_features)))[cols]
y, groups = data['label'].reset_index(drop=True), data['domain_group']

# ---- split by domain: half to fit the correction curve, half to check it ----
gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
va, te = next(gss.split(X, y, groups))
raw = lambda idx: model.predict_proba(X.iloc[idx])[:, 1]
r_va, r_te = raw(va), raw(te)
y_va, y_te = y.iloc[va].values, y.iloc[te].values
print(f"fit half: {len(va)} rows ({y_va.sum()} phishing) | check half: {len(te)} rows ({y_te.sum()} phishing)")
print(f"accuracy at 0.5 on the check half (brand-new data for the model): {accuracy_score(y_te, r_te>=.5):.3f}")
def ece(p, t, bins=10):
    edges = np.linspace(0, 1, bins + 1); tot = 0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i+1]) | (i == bins - 1))
        if m.any(): tot += m.sum() * abs(p[m].mean() - t[m].mean())
    return tot / len(p)

iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(r_va, y_va)
platt = LogisticRegression(C=1e4).fit(r_va.reshape(-1, 1), y_va)
cands = {'isotonic': lambda p: iso.predict(p), 'platt': lambda p: platt.predict_proba(p.reshape(-1, 1))[:, 1]}
print(f"\nTEST set        Brier   ECE")
print(f"raw scores      {brier_score_loss(y_te, r_te):.4f}  {ece(r_te, y_te):.4f}")
scores = {}
for n, f in cands.items():
    scores[n] = brier_score_loss(y_te, f(r_te))
    print(f"{n:<15} {scores[n]:.4f}  {ece(f(r_te), y_te):.4f}")
best = min(scores, key=scores.get); f = cands[best]
print("chosen:", best)

grid = np.linspace(0, 1, 101); ys = np.maximum.accumulate(np.clip(f(grid), 0, 1))
cal_te = np.interp(r_te, grid, ys)
cut = grid[np.searchsorted(ys, 0.5)] if (ys >= 0.5).any() else None
print(f"\ncalibrated 0.5 corresponds to a raw score of about {cut}")
print(f"test at calibrated 0.5: precision {precision_score(y_te, cal_te>=.5):.3f}, recall {recall_score(y_te, cal_te>=.5):.3f}")
print("\nreliability on TEST (calibrated):  predicted range | rows | mean predicted | actually phishing")
edges = np.linspace(0, 1, 6)
for i in range(5):
    m = (cal_te >= edges[i]) & ((cal_te < edges[i+1]) | (i == 4))
    if m.any(): print(f"   {edges[i]:.1f}-{edges[i+1]:.1f} | {m.sum():4d} | {cal_te[m].mean():.2f} | {y_te[m].mean():.2f}")


# ================= MODEL PLOTS =================
os.makedirs('model_figures', exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
TEAL, NAVY, RED, GREY = '#0F766E', '#0F172A', '#B91C1C', '#94A3B8'

# 1. confusion matrices: raw cutoff 0.5 and calibrated cutoff 0.5 (the app's cutoff)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, pred, ttl in [(ax[0], r_te >= 0.5, 'Raw score, cutoff 0.5'), (ax[1], cal_te >= 0.5, 'Calibrated score, cutoff 50% (app)')]:
    cm = confusion_matrix(y_te, pred); a.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha='center', va='center', fontsize=16, color='white' if cm[i, j] > cm.max() / 2 else NAVY)
    a.set_xticks([0, 1]); a.set_xticklabels(['Legitimate', 'Phishing']); a.set_yticks([0, 1]); a.set_yticklabels(['Legitimate', 'Phishing'])
    a.set_xlabel('Predicted'); a.set_ylabel('Actual'); a.set_title(ttl, fontsize=10)
plt.tight_layout(); plt.savefig('model_figures/01_confusion_matrix.png', bbox_inches='tight'); plt.show()

# 2. ROC and precision-recall
fpr, tpr, _ = roc_curve(y_te, r_te); pr, rc, _ = precision_recall_curve(y_te, r_te)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
ax[0].plot(fpr, tpr, color=TEAL, lw=2); ax[0].plot([0, 1], [0, 1], '--', color=GREY)
ax[0].set_xlabel('False positive rate'); ax[0].set_ylabel('True positive rate'); ax[0].set_title(f'ROC curve (AUC = {roc_auc_score(y_te, r_te):.3f})')
ax[1].plot(rc, pr, color=NAVY, lw=2); ax[1].set_xlabel('Recall'); ax[1].set_ylabel('Precision'); ax[1].set_ylim(0, 1.02)
ax[1].axhline(y_te.mean(), ls='--', color=GREY); ax[1].set_title('Precision-recall curve (dashed = chance)')
plt.tight_layout(); plt.savefig('model_figures/02_roc_and_precision_recall.png', bbox_inches='tight'); plt.show()

# 3. feature importance of the deployed Random Forest
rf = model.steps[-1][1] if hasattr(model, 'steps') else model
imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
fig, a = plt.subplots(figsize=(7.5, 5))
a.barh(imp.index, imp.values * 100, color=TEAL); a.set_xlabel('Importance (%)'); a.set_title('Feature importance, deployed Random Forest')
for i, v in enumerate(imp.values * 100): a.text(v + 0.2, i, f'{v:.1f}', va='center', fontsize=8)
plt.tight_layout(); plt.savefig('model_figures/03_feature_importance.png', bbox_inches='tight'); plt.show()

# 4. reliability before vs after calibration
fig, a = plt.subplots(figsize=(5.5, 5)); a.plot([0, 1], [0, 1], '--', color=GREY)
for p_, lab, col in [(r_te, 'Raw score', GREY), (cal_te, 'Calibrated', TEAL)]:
    b = np.linspace(0, 1, 11); xs, ys_ = [], []
    for i in range(10):
        m = (p_ >= b[i]) & ((p_ < b[i+1]) | (i == 9))
        if m.sum() >= 5: xs.append(p_[m].mean()); ys_.append(y_te[m].mean())
    a.plot(xs, ys_, 'o-', color=col, label=lab)
a.set_xlabel('Predicted probability'); a.set_ylabel('Actually phishing'); a.legend(frameon=False); a.set_title('Reliability diagram (fresh data)')
plt.tight_layout(); plt.savefig('model_figures/04_reliability_before_after.png', bbox_inches='tight'); plt.show()

import zipfile
with zipfile.ZipFile('phishrisk_model_figures.zip', 'w') as zf:
    for fn in sorted(os.listdir('model_figures')): zf.write(os.path.join('model_figures', fn), fn)
files.download('phishrisk_model_figures.zip'); print("Saved phishrisk_model_figures.zip")
