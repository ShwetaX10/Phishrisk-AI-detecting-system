"""content_check.py - optional page-content scan for PhishRisk.

Downloads the page's HTML only (JavaScript is never run) and looks for signs of a credential-stealing page.
Safety: http/https only, private and local addresses are blocked at every redirect hop, size and time are limited.
"""
import os, re, socket, ipaddress
from urllib.parse import urlsplit, urljoin
import requests
from bs4 import BeautifulSoup
from reputation import registrable

MAX_BYTES, TIMEOUT, MAX_HOPS = 800_000, 6, 4
HEADERS = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) '
                         'Chrome/120 Safari/537.36 PhishRisk-college-project'}

SECRET_RE = re.compile(r"\botp\b|one[\s-]?time[\s-]?(?:password|pin|code)|\bcvv\b|\bcvc\b|security code|"
                       r"\b(?:atm|upi|debit)[\s-]?pin\b|\bpin\b(?![\s-]*code)|\bcard[\s-]?(?:number|no)\b|\b(?:credit|debit) card\b")
IDENT_RE = re.compile(r"aadhaar|aadhar|\bpan[\s-]?(?:card|number|no)\b|\bssn\b|social security|passport number|"
                      r"bank account|account number|\bifsc\b")
URGENT_RE = re.compile(r"account (?:will be|has been|is) (?:blocked|suspended|locked|closed|deactivated|restricted)|"
                       r"verify your (?:account|identity|details)|within (?:24|48) hours|last warning|"
                       r"kyc (?:update|expire|expired|pending|verification)")
BRANDS = {'state bank': 'sbi', 'sbi': 'sbi', 'hdfc': 'hdfc', 'icici': 'icici', 'axis bank': 'axisbank', 'paytm': 'paytm',
          'phonepe': 'phonepe', 'irctc': 'irctc', 'paypal': 'paypal', 'amazon': 'amazon', 'netflix': 'netflix',
          'microsoft': 'microsoft', 'apple id': 'apple', 'income tax': 'incometax', 'epfo': 'epfindia', 'aadhaar': 'uidai'}


def _allow_local():
    return os.environ.get('PHISHRISK_ALLOW_LOCAL') == '1'      # testing only


def _host_ok(host):
    """Reject hosts that point at private, loopback or link-local addresses (SSRF guard)."""
    if _allow_local():
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split('%')[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def fetch_html(url):
    """Returns (html, final_url, error). Follows redirects by hand so every hop is checked."""
    for _ in range(MAX_HOPS + 1):
        parts = urlsplit(url)
        if parts.scheme not in ('http', 'https') or not parts.hostname or not _host_ok(parts.hostname):
            return None, url, 'address blocked or invalid'
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=False, stream=True)
        except requests.RequestException:
            return None, url, 'could not open the page'
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get('Location')
            r.close()
            if not loc:
                return None, url, 'bad redirect'
            url = urljoin(url, loc)
            continue
        if 'html' not in r.headers.get('Content-Type', '').lower():
            r.close()
            return None, url, 'not an HTML page'
        body = r.raw.read(MAX_BYTES, decode_content=True)
        enc = r.encoding or 'utf-8'
        r.close()
        return body.decode(enc, errors='ignore'), url, None
    return None, url, 'too many redirects'


def _clean(text):
    return re.sub(r'[_\-\.]+', ' ', text.lower())


def analyze_html(html, page_url):
    """Pure function: returns (signals, notes). signals is a list of (label, weight)."""
    soup = BeautifulSoup(html, 'html.parser')
    host = (urlsplit(page_url).hostname or '').lower()
    sig, notes = [], []

    labels = {l.get('for'): l.get_text(' ') for l in soup.find_all('label') if l.get('for')}
    def prompts(scope):
        out = []
        for el in scope.find_all(['input', 'textarea', 'select']):
            if (el.get('type') or '').lower() in ('hidden', 'submit', 'button', 'checkbox', 'radio', 'password'):
                continue
            bits = [str(el.get(a, '')) for a in ('name', 'id', 'placeholder', 'aria-label', 'title')]
            bits.append(labels.get(el.get('id'), ''))
            out.append(_clean(' '.join(bits)))
        return out

    has_pw = soup.find('input', attrs={'type': re.compile(r'^password$', re.I)}) is not None
    if has_pw:
        sig.append(('has a password field', 2))

    all_prompts = ' | '.join(prompts(soup))
    gform = host.endswith('docs.google.com') and '/forms' in urlsplit(page_url).path
    if gform:
        m = re.search(r'FB_PUBLIC_LOAD_DATA_\s*=\s*(.*?);\s*</script>', html, re.S)
        blob = _clean(m.group(1)) if m else ''
        if not blob:
            notes.append('could not read the Google Form questions')
        all_prompts += ' | ' + blob
        if re.search(r'\bpassword\b', blob):
            sig.append(('this Google Form asks for or mentions a password', 3))
    if SECRET_RE.search(all_prompts):
        sig.append(('asks for or mentions a secret code or card detail (OTP/CVV/PIN/card number)', 3))
    if IDENT_RE.search(all_prompts):
        sig.append(('asks for or mentions identity/bank details (Aadhaar/PAN/account number)', 2))

    for form in soup.find_all('form'):
        action = (form.get('action') or '').strip()
        if not action or action.startswith(('#', 'javascript:')):
            continue
        target = (urlsplit(urljoin(page_url, action)).hostname or '').lower()
        sensitive = form.find('input', attrs={'type': re.compile(r'^password$', re.I)}) or SECRET_RE.search(' | '.join(prompts(form)))
        if target and host and registrable(target) != registrable(host) and sensitive:
            sig.append((f'a sensitive form sends data to another domain ({target})', 3))
            break

    head = ' '.join([soup.title.get_text(' ') if soup.title else ''] +
                    [h.get_text(' ') for h in soup.find_all(['h1', 'h2'])[:4]]).lower()
    if gform and m:
        head += ' ' + blob[:300]
    for brand, kw in BRANDS.items():
        if re.search(r'\b' + re.escape(brand) + r'\b', head) and kw not in host:
            sig.append((f'page says "{brand}" but the domain is not {kw}', 2))
            break

    for t in soup(['script', 'style']):
        t.decompose()
    if URGENT_RE.search(soup.get_text(' ', strip=True).lower()[:4000]):
        sig.append(('uses urgent wording (blocked/suspended/KYC/24 hours)', 1))
    return sig, notes


def scan_page(url):
    html, final_url, err = fetch_html(url)
    if err:
        return {'ok': False, 'note': err, 'signals': [], 'score': 0}
    signals, notes = analyze_html(html, final_url)
    return {'ok': True, 'note': '; '.join(notes), 'signals': signals,
            'score': sum(w for _, w in signals), 'final_url': final_url}
