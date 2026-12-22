# ===== PhishRisk: exploratory data analysis (EDA) =====
# Run in Google Colab. SOURCE = "live" rebuilds a dataset from OpenPhish + Tranco (no files needed).
# SOURCE = "csv" lets you upload your own CSV with the columns: url, label  (label: 1 = phishing, 0 = legitimate)
SOURCE = "live"

import re, math, io, os, time, random, zipfile
import concurrent.futures as cf
from urllib.parse import urlsplit, urljoin
import numpy as np, pandas as pd, requests
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from google.colab import files
from bs4 import BeautifulSoup

plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
LEG, PHI = '#0F766E', '#B91C1C'          # teal = legitimate, red = phishing
HDR = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36'}
SECOND = {'co', 'com', 'ac', 'gov', 'org', 'net', 'edu', 'nic'}
def reg(host):
    p = host.split(':')[0].strip('.').split('.')
    return '.'.join(p[-3:]) if len(p) >= 3 and p[-2] in SECOND and len(p[-1]) == 2 else '.'.join(p[-2:])

def extract_features(url):
    f = {}
    parsed = urlsplit(url if '://' in url else 'http://' + url)
    host = parsed.netloc.lower(); path = parsed.path; query = parsed.query
    f['url_length'] = len(url); f['hostname_length'] = len(host); f['path_length'] = len(path)
    f['num_subdomains'] = host.count('.'); f['uses_https'] = 1 if parsed.scheme == 'https' else 0
    f['has_ip'] = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host.split(':')[0]) else 0
    f['num_special_chars'] = sum(url.count(c) for c in ['-', '_', '@', '%'])
    f['num_digits'] = sum(c.isdigit() for c in url)
    f['entropy'] = -sum((url.count(c)/len(url)) * math.log2(url.count(c)/len(url)) for c in set(url)) if url else 0
    f['keyword_count'] = sum(1 for k in ['login', 'verify', 'secure', 'account', 'update', 'signin', 'bank'] if k in url.lower())
    f['is_shortened'] = 1 if any(s in host for s in ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly']) else 0
    f['num_query_params'] = query.count('='); f['has_at_symbol'] = 1 if '@' in url else 0
    f['num_dots'] = url.count('.'); f['tld_length'] = len(host.split('.')[-1]) if '.' in host else 0
    f['has_non_ascii'] = 1 if any(ord(c) > 127 for c in host) else 0
    try: host.encode('ascii'); f['is_punycode_needed'] = 0
    except UnicodeEncodeError: f['is_punycode_needed'] = 1
    return f

# ---------- 1. load or rebuild the data ----------
if SOURCE == "csv":
    up = files.upload(); data = pd.read_csv(list(up)[0])[['url', 'label']]
else:
    phish = [u.strip() for u in requests.get('https://openphish.com/feed.txt', headers=HDR, timeout=30).text.splitlines() if u.strip().startswith('http')][:400]
    z = zipfile.ZipFile(io.BytesIO(requests.get('https://tranco-list.eu/top-1m.csv.zip', headers=HDR, timeout=120).content))
    doms = []
    with z.open(z.namelist()[0]) as fh:
        for line in fh:
            rank, d = line.decode().strip().split(',', 1)
            if int(rank) <= 1500: doms.append(d)
            else: break
    def crawl(d):
        out = []
        try:
            h = requests.get('https://' + d + '/', headers=HDR, timeout=5)
            if h.status_code != 200 or 'html' not in h.headers.get('Content-Type', '').lower(): return out
            out.append(h.url); seen = set(out)
            for a in BeautifulSoup(h.text[:400000], 'html.parser').find_all('a', href=True):
                u = urljoin(h.url, a['href']).split('#')[0]
                if u.startswith('http') and reg(urlsplit(u).netloc) == reg(d) and u not in seen: seen.add(u); out.append(u)
                if len(out) >= 4: break
        except Exception: pass
        return out
    print("Crawling legitimate sites (about 2 minutes)...")
    legit = []
    with cf.ThreadPoolExecutor(40) as ex:
        for r in ex.map(crawl, doms): legit += r
    random.seed(7)
    if len(legit) > 4 * len(phish): legit = random.sample(legit, 4 * len(phish))
    data = pd.DataFrame({'url': legit + phish, 'label': [0]*len(legit) + [1]*len(phish)})

n0 = len(data); data = data.dropna().drop_duplicates('url').reset_index(drop=True)
X = pd.DataFrame(list(data['url'].apply(extract_features)))
df = pd.concat([data, X], axis=1)
df['domain'] = df['url'].apply(lambda u: reg(urlsplit(u if '://' in u else 'http://' + u).netloc.lower()))
df['tld'] = df['domain'].str.split('.').str[-1]
df['has_path'] = (df['path_length'] > 1).astype(int)
y = df['label']; L, P = df[y == 0], df[y == 1]
os.makedirs('eda_figures', exist_ok=True)
FEATS = list(X.columns)

# ---------- 2. dataset overview ----------
print("\n=== DATASET OVERVIEW ===")
print(f"rows: {len(df)} (removed {n0 - len(df)} duplicate/blank rows) | legitimate {len(L)} | phishing {len(P)} | ratio {len(L)/max(len(P),1):.1f}:1")
print(f"unique domains: {df['domain'].nunique()} (legitimate {L['domain'].nunique()}, phishing {P['domain'].nunique()})")
print(f"missing values in features: {int(X.isna().sum().sum())}")
summ = pd.DataFrame({'legit_mean': L[FEATS].mean(), 'phish_mean': P[FEATS].mean(), 'legit_median': L[FEATS].median(), 'phish_median': P[FEATS].median()}).round(2)
print("\n=== FEATURE SUMMARY BY CLASS ===\n", summ.to_string())
summ.to_csv('eda_figures/feature_summary_by_class.csv')

# ---------- 3. class balance and dataset-bias checks ----------
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
ax[0].bar(['Legitimate', 'Phishing'], [len(L), len(P)], color=[LEG, PHI]); ax[0].set_title('Class balance (rows)')
for i, v in enumerate([len(L), len(P)]): ax[0].text(i, v, str(v), ha='center', va='bottom')
for a, col, t in [(ax[1], 'uses_https', 'Uses HTTPS (%)'), (ax[2], 'has_path', 'Has a path after the domain (%)'), (ax[3], 'keyword_count', 'Has login/verify/secure word (%)')]:
    vals = [(L[col] > (0 if col == 'keyword_count' else 0)).mean() * 100, (P[col] > 0).mean() * 100]
    a.bar(['Legitimate', 'Phishing'], vals, color=[LEG, PHI]); a.set_ylim(0, 105); a.set_title(t)
    for i, v in enumerate(vals): a.text(i, v + 1, f'{v:.0f}%', ha='center')
plt.tight_layout(); plt.savefig('eda_figures/01_class_balance_and_bias_checks.png', bbox_inches='tight'); plt.show()

# ---------- 4. distributions ----------
cols = ['url_length', 'hostname_length', 'path_length', 'num_subdomains', 'entropy', 'num_digits']
fig, axes = plt.subplots(2, 3, figsize=(14, 6.4))
for a, c in zip(axes.ravel(), cols):
    hi = df[c].quantile(0.99); bins = np.linspace(df[c].min(), hi if hi > df[c].min() else df[c].min() + 1, 30)
    a.hist(L[c].clip(upper=hi), bins=bins, alpha=0.6, color=LEG, label='Legitimate', density=True)
    a.hist(P[c].clip(upper=hi), bins=bins, alpha=0.6, color=PHI, label='Phishing', density=True)
    a.set_title(c); a.set_ylabel('density')
axes[0, 0].legend(); plt.suptitle('Feature distributions by class (top 1% clipped)', y=1.01)
plt.tight_layout(); plt.savefig('eda_figures/02_feature_distributions.png', bbox_inches='tight'); plt.show()

# ---------- 5. correlation ----------
corr = X.loc[:, X.std() > 0].corr()
fig, a = plt.subplots(figsize=(8.5, 7))
im = a.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
a.set_xticks(range(len(corr))); a.set_xticklabels(corr.columns, rotation=75, ha='right', fontsize=8)
a.set_yticks(range(len(corr))); a.set_yticklabels(corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)): a.text(j, i, f'{corr.iloc[i, j]:.1f}', ha='center', va='center', fontsize=6)
plt.colorbar(im, fraction=0.04); a.set_title('Correlation between features')
plt.tight_layout(); plt.savefig('eda_figures/03_correlation_heatmap.png', bbox_inches='tight'); plt.show()
pairs = [(corr.index[i], corr.columns[j], corr.iloc[i, j]) for i in range(len(corr)) for j in range(i + 1, len(corr)) if abs(corr.iloc[i, j]) > 0.8]
print("\n=== STRONGLY CORRELATED FEATURE PAIRS (|r| > 0.8) ===")
for a1, b1, r in sorted(pairs, key=lambda t: -abs(t[2])): print(f"  {a1} <-> {b1}: {r:.2f}")

# ---------- 6. which single features separate the classes ----------
auc = {c: roc_auc_score(y, df[c]) for c in FEATS if df[c].nunique() > 1}
sep = pd.Series({c: abs(v - 0.5) * 2 for c, v in auc.items()}).sort_values()
fig, a = plt.subplots(figsize=(7.5, 5.2))
a.barh(sep.index, sep.values, color=[PHI if auc[c] > 0.5 else LEG for c in sep.index])
a.set_xlabel('class separation (0 = none, 1 = perfect)'); a.set_title('How well each feature alone separates the classes')
a.text(0.99, 0.02, 'red: higher in phishing\nteal: higher in legitimate', transform=a.transAxes, ha='right', fontsize=8)
plt.tight_layout(); plt.savefig('eda_figures/04_feature_separation.png', bbox_inches='tight'); plt.show()
print("\n=== TOP 5 SEPARATING FEATURES ===")
for c in sep.index[::-1][:5]: print(f"  {c}: separation {sep[c]:.2f} ({'higher' if auc[c] > 0.5 else 'lower'} in phishing)")

# ---------- 7. top-level domains ----------
top = df['tld'].value_counts().head(10).index
t = pd.DataFrame({'Legitimate': L['tld'].value_counts(normalize=True).reindex(top).fillna(0) * 100,
                  'Phishing': P['tld'].value_counts(normalize=True).reindex(top).fillna(0) * 100})
a = t.plot(kind='bar', figsize=(9, 3.8), color=[LEG, PHI]); a.set_ylabel('% of class'); a.set_title('Most common TLDs')
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig('eda_figures/05_top_tlds.png', bbox_inches='tight'); plt.show()

# ---------- 8. save everything ----------
df.drop(columns=['domain', 'tld', 'has_path']).to_csv('eda_figures/dataset_with_features.csv', index=False)
with zipfile.ZipFile('phishrisk_eda.zip', 'w') as zf:
    for fn in sorted(os.listdir('eda_figures')): zf.write(os.path.join('eda_figures', fn), fn)
files.download('phishrisk_eda.zip'); print("\nSaved phishrisk_eda.zip (5 figures + 2 tables)")
