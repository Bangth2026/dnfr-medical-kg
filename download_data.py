"""Download the public inputs into data/ and check them against the checksums of the files
the published results were computed from."""
import hashlib, os, subprocess, sys, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(ROOT, "data")
FILES = {
    # Hetionet v1.0 (Himmelstein et al., eLife 2017), CC0
    "hetionet-nodes.tsv": ("https://raw.githubusercontent.com/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-nodes.tsv",
                           "d2789861ab5b977dcee3c23ac9c9f7ce"),
    "h.sif.gz": ("https://media.githubusercontent.com/media/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz",
                 "b4b2ab8890d403c2077a65e0f34fc4d9"),
    # PrimeKG (Chandak et al., Sci Data 2023), Harvard Dataverse doi:10.7910/DVN/IXA7BM, kg.csv
    "primekg_kg.csv": ("https://dataverse.harvard.edu/api/access/datafile/6180620",
                       "aac8191d4fbc5bf09cdf8c3c78b4e75f"),
}


UA = "Mozilla/5.0 (X11; Linux x86_64) dnfr-medical-kg download script"


def fetch(url, p):
    """Download url to p. Harvard Dataverse rejects urllib's default User-Agent (HTTP 403), so send a browser-like
    one, and fall back to curl and wget. Writes to a temporary file first, so a failed download leaves nothing."""
    tmp = p + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    except Exception as e:
        print("  urllib failed:", e, "- trying curl / wget")
        for cmd in (["curl", "-fL", "--retry", "3", "-A", UA, "-o", tmp, url], ["wget", "-q", "-U", UA, "-O", tmp, url]):
            try:
                if subprocess.run(cmd).returncode == 0:
                    break
            except FileNotFoundError:
                continue
        else:
            if os.path.exists(tmp):
                os.remove(tmp)
            sys.exit(f"could not download {url}; download it in a browser and save it as {p}")
    os.replace(tmp, p)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


os.makedirs(D, exist_ok=True)
for name, (url, ref) in FILES.items():
    p = os.path.join(D, name)
    if not os.path.exists(p):
        print("downloading", name); fetch(url, p)
    got = md5(p)
    print(f"{name}: {'OK' if got == ref else 'CHECKSUM DIFFERS (' + got + ')'}")
