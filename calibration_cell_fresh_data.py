import re, math, json, joblib
import numpy as np, pandas as pd
from urllib.parse import urlsplit
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, accuracy_score, precision_score, recall_score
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

out = {"method": best, "x": [round(float(v), 4) for v in grid], "y": [round(float(v), 4) for v in ys],
       "n_fit": int(len(va)), "brier_raw": round(float(brier_score_loss(y_te, r_te)), 4),
       "brier_calibrated": round(float(brier_score_loss(y_te, cal_te)), 4),
       "ece_raw": round(float(ece(r_te, y_te)), 4), "ece_calibrated": round(float(ece(cal_te, y_te)), 4)}
json.dump(out, open('calibration.json', 'w'))
files.download('calibration.json')
print("\nSaved calibration.json")
