"""reputation.py - reputation signals for PhishRisk: Tranco rank and domain age (RDAP).

Adds context the URL text cannot give. It never overrides the typosquat/homograph rules.
"""
import os, re, json, ssl, urllib.request
from datetime import datetime, timezone
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
TRANCO_FILE = os.path.join(HERE, 'data', 'tranco_top100k.txt')
SECOND_LEVEL = {'co', 'com', 'ac', 'gov', 'org', 'net', 'edu', 'nic'}

# Platforms where anyone can publish a page: the platform's good name does NOT vouch for the page.
SHARED_HOSTS = ['sites.google.com', 'docs.google.com', 'drive.google.com', 'forms.gle', 'forms.office.com',
                'storage.googleapis.com', 'github.io', 'netlify.app', 'vercel.app', 'pages.dev', 'blogspot.com',
                'wordpress.com', 'wixsite.com', 'weebly.com', 'web.app', 'firebaseapp.com', 'herokuapp.com',
                'glitch.me', 'notion.site', 'sharepoint.com', 'onedrive.live.com', 'typeform.com', 'azurewebsites.net',
                'cloudfront.net', 'amazonaws.com', 'appspot.com', 'ngrok.io', 'ngrok-free.app', 'onrender.com',
                'pythonanywhere.com', 'repl.co', 'replit.app', 'surge.sh', 'carrd.co', 'webflow.io', 'bubbleapps.io',
                'myshopify.com', 'squarespace.com', 'wixsite.com']

IP_RE = re.compile(r'^\d+(\.\d+){0,3}$')
_RANKS = None
_AGE_CACHE = {}
try:
    import certifi
    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _CTX = None


try:
    import tldextract
    _PRIV = tldextract.TLDExtract(include_psl_private_domains=True, suffix_list_urls=(), cache_dir=None)
    _ICANN = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
except Exception:
    _PRIV = _ICANN = None


def _regd(ext):
    return getattr(ext, 'top_domain_under_public_suffix', None) or ext.registered_domain


def registrable(host):
    """Registered domain. Hosting providers count as suffixes, so a.azurewebsites.net is its own domain."""
    host = host.strip('.')
    if _PRIV is not None:
        r = _regd(_PRIV(host))
        if r:
            return r
    parts = host.split('.')
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
        return '.'.join(parts[-3:])
    return '.'.join(parts[-2:])


def is_shared(host):
    """True when anyone can publish pages under this host (hosting platforms, free site builders)."""
    if any(host == s or host.endswith('.' + s) for s in SHARED_HOSTS):
        return True
    if _PRIV is not None and _ICANN is not None:
        return _regd(_PRIV(host)) != _regd(_ICANN(host))
    return False


def _ranks():
    global _RANKS
    if _RANKS is None:
        _RANKS = {}
        try:
            with open(TRANCO_FILE, encoding='utf-8') as f:
                for i, line in enumerate(f, 1):
                    if line.strip():
                        _RANKS[line.strip()] = i
        except FileNotFoundError:
            pass
    return _RANKS


def domain_age_days(domain, timeout=4):
    """Domain age in days from the public RDAP service, or None if it cannot be found."""
    if domain in _AGE_CACHE:
        return _AGE_CACHE[domain]
    age = None
    try:
        req = urllib.request.Request('https://rdap.org/domain/' + domain,
                                     headers={'Accept': 'application/rdap+json', 'User-Agent': 'PhishRisk-college-project'})
        with urllib.request.urlopen(req, timeout=timeout, context=_CTX) as r:
            data = json.load(r)
        for ev in data.get('events', []):
            if ev.get('eventAction') == 'registration':
                created = datetime.fromisoformat(ev['eventDate'].replace('Z', '+00:00'))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - created).days
                break
    except Exception:
        age = None
    _AGE_CACHE[domain] = age
    return age


def assess(url):
    host = urlsplit(url).netloc.lower().split('@')[-1].split(':')[0]
    if not host or IP_RE.match(host):
        return {'domain': host, 'shared_host': False, 'rank': None, 'age_days': None}
    dom = registrable(host)
    shared = is_shared(host)
    rank = None if shared else _ranks().get(dom)
    age = None if (shared or rank) else domain_age_days(dom)   # skip the lookup when it cannot change the result
    return {'domain': dom, 'shared_host': shared, 'rank': rank, 'age_days': age}


def adjust(prob, rep):
    """Move the model score using reputation. Returns (new_score, list_of_notes)."""
    p, notes = prob, []
    if rep['rank'] and not rep['shared_host']:
        p = min(p * 0.6, 0.45)
        notes.append(f"established site (Tranco top 100k, rank {rep['rank']:,})")
    age = rep['age_days']
    if age is not None:
        if age < 30:
            p += 0.25; notes.append(f'domain registered only {age} days ago')
        elif age < 180:
            p += 0.12; notes.append(f'domain is only {age} days old')
        elif age > 1825:
            p -= 0.08; notes.append(f'domain is {age // 365} years old')
    if rep['shared_host']:
        notes.append('hosted on a shared platform, so the platform name does not vouch for this page')
    return max(0.0, min(p, 0.99)), notes
