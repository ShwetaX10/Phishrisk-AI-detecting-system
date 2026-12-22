"""build_tranco.py - run once. Saves the top 100,000 Tranco domains to data/tranco_top100k.txt.

Usage:  python3 build_tranco.py                (downloads the list)
        python3 build_tranco.py /path/top-1m.csv.zip   (uses a zip you already downloaded)
"""
import io, os, sys, ssl, zipfile, urllib.request

URL = 'https://tranco-list.eu/top-1m.csv.zip'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'tranco_top100k.txt')
os.makedirs(os.path.dirname(OUT), exist_ok=True)

if len(sys.argv) > 1:
    data = open(sys.argv[1], 'rb').read()
else:
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    print('Downloading Tranco list...')
    req = urllib.request.Request(URL, headers={'User-Agent': 'PhishRisk-college-project'})
    data = urllib.request.urlopen(req, timeout=120, context=ctx).read()

z = zipfile.ZipFile(io.BytesIO(data))
n = 0
with z.open(z.namelist()[0]) as f, open(OUT, 'w', encoding='utf-8') as out:
    for line in f:
        rank, dom = line.decode().strip().split(',', 1)
        out.write(dom + '\n')
        n += 1
        if n >= 100000:
            break
print('Saved', n, 'domains to', OUT)
