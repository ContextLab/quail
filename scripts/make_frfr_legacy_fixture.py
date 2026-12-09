"""
Makes tests/data/legacy/frfr_newstr.egg, a small excerpt of a real quail 0.2.x
egg saved under Python 2 with the `future` package installed

Origin: exp2.egg (the "category" condition) of the FRFR experiments (Manning,
Whitaker, Fitzpatrick, Lee, Frantz, Bollinger, Romanova, Field & Heusser,
2023, PsyArXiv, doi:10.31234/osf.io/erzfp), downloaded from
https://www.dropbox.com/s/kliq92lta7mvqcc/exp2.egg?dl=1 (the URL that
https://github.com/ContextLab/FRFR-analyses code/dataloader.py uses). The file
was saved with deepdish on 10 June 2018; its 'item' and 'firstLetter' strings
are pickles of `future.types.newstr`.

The excerpt keeps the first two subjects (i0, i1) and their first two lists
(i0, i1), presented and recalled, and the first two entries of meta['ids'].
Every group and attribute below them is copied unchanged with h5py (so the
pickled bytes are the original ones); only the TITLE attributes of the
shortened lists ('list:N') are rewritten to the new lengths, and a soft link
(deepdish's way of storing a value saved twice once) whose target was not kept
is replaced by a copy of its target.

Usage: python scripts/make_frfr_legacy_fixture.py <path to exp2.egg> <output>
"""
import sys

import h5py
import numpy as np

KEEP = 2


def copy_attrs(src, dst):
    for name in src.attrs:
        dst.attrs.create(name, src.attrs[name], dtype=src.attrs.get_id(name).dtype)


def retitle(group, n):
    group.attrs.create('TITLE', np.bytes_(('list:%d' % n).encode()))


def main(source, output):
    with h5py.File(source, 'r') as src, h5py.File(output, 'w') as dst:
        copy_attrs(src, dst)
        for key in src:
            if key in ('pres', 'rec'):
                top = dst.create_group(key)
                copy_attrs(src[key], top)
                retitle(top, KEEP)
                for s in range(KEEP):
                    subj = top.create_group('i%d' % s)
                    copy_attrs(src[key]['i%d' % s], subj)
                    retitle(subj, KEEP)
                    for li in range(KEEP):
                        src.copy(src[key]['i%d' % s]['i%d' % li], subj, name='i%d' % li)
            elif key == 'meta':
                meta = dst.create_group('meta')
                copy_attrs(src['meta'], meta)
                ids = meta.create_group('ids')
                sids = src['meta']['ids']
                for name in sids.attrs:
                    if name.startswith('i') and name[1:].isdigit():
                        if int(name[1:]) >= KEEP:
                            continue
                    ids.attrs.create(name, sids.attrs[name],
                                     dtype=sids.attrs.get_id(name).dtype)
                retitle(ids, KEEP)
            else:
                src.copy(src[key], dst, name=key)
        # deepdish stored values saved twice once, with soft links to them;
        # a link whose target was not kept is replaced by a copy of it
        dangling = []

        def find(name, link):
            if isinstance(link, h5py.SoftLink) and link.path not in dst:
                dangling.append((name, link.path))
        dst.visititems_links(find)
        for name, target in dangling:
            parent, _, leaf = name.rpartition('/')
            del dst[name]
            src.copy(src[target], dst[parent] if parent else dst, name=leaf,
                     expand_soft=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
