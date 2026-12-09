"""Downloads the Penn archive files from the Wayback Machine, checks them and unpacks them.

    python scripts/penn/fetch_archives.py --archives <dir> --raw <dir> [--only ARCHIVE ...]
        [--all]

For each archive used by an egg of specs.EGGS (all archives of archives.py with --all):
downloads ``source_url`` of archives.py into ``<archives>/<archive>/<file name>`` (a file
already there is kept if its sha256 is right), checks its sha256 against archives.py (a
mismatch is an error), and unpacks it into ``<raw>/<archive>/``, the folder layout that
convert_all.py reads.  A ``<raw>/<archive>`` folder that already exists is left as it is.

The archives are untrusted input: every member is listed first, and an archive with
absolute paths, ``..``, links leaving the folder or device files is refused; unpacking uses
``tarfile`` with ``filter="data"``.  Nothing in the archives is run.
"""
import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import specs  # noqa: E402
from archives import ARCHIVES  # noqa: E402

USER_AGENT = 'quail-dataset-fetch (https://github.com/ContextLab/quail)'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def used_archives():
    return sorted({v[0] for v in specs.EGGS.values()})


def download(url, dest):
    tmp = dest + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, 'wb') as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    os.replace(tmp, dest)


def fetch(archive, archives_dir):
    """Path of the checked archive file (downloaded if needed)."""
    src = ARCHIVES[archive]
    name = src['source_url'].rsplit('/', 1)[1]
    folder = os.path.join(archives_dir, archive)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if os.path.exists(path) and sha256(path) == src['sha256']:
        print('%-14s %s: already there, sha256 ok' % (archive, name), flush=True)
        return path
    print('%-14s downloading %s' % (archive, src['source_url']), flush=True)
    download(src['source_url'], path)
    digest = sha256(path)
    if digest != src['sha256']:
        raise ValueError('%s: sha256 %s, expected %s (archives.py)' % (path, digest, src['sha256']))
    print('%-14s %s: sha256 ok' % (archive, name), flush=True)
    return path


def unsafe(member):
    parts = member.name.split('/')
    if member.name.startswith('/') or '..' in parts or member.isdev():
        return True
    if member.issym() or member.islnk():
        return member.linkname.startswith('/') or '..' in member.linkname.split('/')
    return False


def unpack(path, dest):
    with open(path, 'rb') as f:
        mode = 'r:gz' if f.read(2) == b'\x1f\x8b' else 'r:'
    with tarfile.open(path, mode) as t:
        members = t.getmembers()
        bad = [m.name for m in members if unsafe(m)]
        if bad:
            raise ValueError('%s: refused, unsafe entries %r' % (path, bad[:5]))
        os.makedirs(dest)
        t.extractall(dest, members=members, filter='data')
    return len(members)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--archives', required=True, help='folder for the downloaded archive files')
    ap.add_argument('--raw', required=True, help='folder to unpack into (convert_all.py --raw)')
    ap.add_argument('--only', nargs='*', help='archive names (keys of archives.py)')
    ap.add_argument('--all', action='store_true',
                    help='all archives of archives.py, not only those used by an egg')
    args = ap.parse_args(argv)
    names = args.only or (sorted(ARCHIVES) if args.all else used_archives())
    unknown = [n for n in names if n not in ARCHIVES]
    if unknown:
        raise SystemExit('unknown archives: %s' % ', '.join(unknown))
    for archive in names:
        path = fetch(archive, args.archives)
        dest = os.path.join(args.raw, archive)
        if os.path.isdir(dest) and os.listdir(dest):
            print('%-14s %s exists, not unpacked again' % (archive, dest), flush=True)
            continue
        n = unpack(path, dest)
        print('%-14s unpacked %d members into %s' % (archive, n, dest), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
