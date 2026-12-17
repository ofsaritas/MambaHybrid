"""Download title and abstract of every cited work from public bibliographic services.

Each file evidence/abstracts/<key>.txt records the service and URL it came from. The evidence
ledger quotes these files, so that a sentence about a cited work can be checked against its text.
Sources, tried in this order: arXiv API, OpenAlex, Crossref, Semantic Scholar.
"""
import glob
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

EXP = Path(__file__).parent
MAN = EXP.parent / 'manuscript'
OUT = EXP / 'evidence' / 'abstracts'
ARXIV = {'gu2023mamba': '2312.00752', 'hendrycks2017baseline': '1610.02136', 'liu2020energy': '2010.03759',
         'gu2022s4': '2111.00396', 'loshchilov2019adamw': '1711.05101', 'lin2017focal': '1708.02002',
         'chawla2002smote': '1106.1813'}


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'reference-check/1.0'})
    return urllib.request.urlopen(req, timeout=40).read().decode('utf-8', 'replace')


def norm(s):
    return re.sub(r'[^a-z0-9]', '', re.sub(r'<[^>]+>', '', s).lower())


def from_arxiv(key, title, doi):
    if key not in ARXIV:
        return None
    url = f'http://export.arxiv.org/api/query?id_list={ARXIV[key]}'
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    e = ET.fromstring(get(url)).find('a:entry', ns)
    return url, e.find('a:title', ns).text, e.find('a:summary', ns).text


def from_openalex(key, title, doi):
    if doi:
        url = 'https://api.openalex.org/works/doi:' + urllib.parse.quote(doi)
        w = json.loads(get(url))
    else:
        url = 'https://api.openalex.org/works?per-page=5&search=' + urllib.parse.quote(title)
        w = next((x for x in json.loads(get(url))['results'] if norm(x.get('title') or '') == norm(title)), None)
    if not w or not w.get('abstract_inverted_index'):
        return None
    words = sorted((p, t) for t, ps in w['abstract_inverted_index'].items() for p in ps)
    return url, w['title'], ' '.join(t for _, t in words)


def from_crossref(key, title, doi):
    if not doi:
        return None
    url = 'https://api.crossref.org/works/' + urllib.parse.quote(doi)
    m = json.loads(get(url))['message']
    if not m.get('abstract'):
        return None
    return url, m['title'][0], re.sub(r'<[^>]+>', ' ', m['abstract'])


def from_s2(key, title, doi):
    base = 'https://api.semanticscholar.org/graph/v1/paper/'
    url = (base + 'DOI:' + urllib.parse.quote(doi) if doi else
           base + 'search/match?query=' + urllib.parse.quote(title)) + ('?' if doi else '&') + 'fields=title,abstract'
    w = json.loads(get(url))
    w = w['data'][0] if 'data' in w else w
    if not w.get('abstract') or norm(w['title'])[:30] != norm(title)[:30]:
        return None
    return url, w['title'], w['abstract']


def cited_entries():
    tex = ''.join(Path(f).read_text(encoding='utf-8') for f in glob.glob(str(MAN / 'src' / '*.tex')))
    cited = []
    for g in re.findall(r'\\cite\w*\{([^}]*)\}', tex):
        cited += [k.strip() for k in g.split(',') if k.strip() not in cited]
    bib = (MAN / 'refs.bib').read_text(encoding='utf-8')
    for block in re.split(r'(?m)^(?=@)', bib):
        m = re.match(r'@\w+\{\s*([^,\s]+)', block)
        if m and m.group(1) in cited:
            t = re.search(r'(?im)^\s*title\s*=\s*[{"](.*)[}"]\s*,?\s*$', block)
            d = re.search(r'(?i)\bdoi\s*=\s*[{"]([^}"]+)', block)
            doi = re.sub(r'^https?://(dx\.)?doi\.org/', '', d.group(1)) if d else None
            yield m.group(1), re.sub(r'[{}]', '', t.group(1)), doi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for key, title, doi in cited_entries():
        dst = OUT / f'{key}.txt'
        if dst.exists():
            continue
        for source in (from_arxiv, from_openalex, from_crossref, from_s2):
            try:
                hit = source(key, title, doi)
            except Exception as ex:
                print(f'  {key} {source.__name__}: {type(ex).__name__} {ex}')
                hit = None
            time.sleep(1.1)
            if hit:
                url, found, abstract = hit
                if norm(found)[:30] != norm(title)[:30]:
                    print(f'  {key} {source.__name__}: title differs: {found}')
                    continue
                dst.write_text(f'source: {url}\ntitle: {" ".join(found.split())}\n\n{" ".join(abstract.split())}\n',
                               encoding='utf-8')
                print(key, '<-', source.__name__)
                break
        else:
            missing.append(key)
    print('no abstract found:', missing)


if __name__ == '__main__':
    main()
