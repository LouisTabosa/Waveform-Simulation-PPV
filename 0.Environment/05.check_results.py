#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
05.check_results.py — compares the outputs on disk with the reference ones
============================================================================

The JSON and CSV files under <folder>/RESULTS/ are the numbers behind the
article. They are committed, so a fresh clone already holds them; running an
analysis overwrites its own file. This script compares every file on disk
with the copy kept in 0.Environment/reference_outputs.tar.gz:

  identical     same numbers (relative difference below 1e-9)
  close         largest relative difference below 1e-3 (other versions of
                numpy, scipy or the learners)
  DIFFERENT     something larger: the differing entries are listed
  missing       the file is not on disk

Dates, run times and free-text notes are ignored.

Usage: python3 0.Environment/05.check_results.py [text in the path] [-v]
  python3 0.Environment/05.check_results.py                  # everything
  python3 0.Environment/05.check_results.py heldout_per_fold # one result
Needs only the Python standard library. Exit code 1 if anything differs.
============================================================================
"""
import csv
import io
import json
import math
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, '0.Environment', 'reference_outputs.tar.gz')
# written by the scripts but not results
SKIP = {'_doc', '_comment', '_schema', '_env', '_geral', 'criado', 'gerado',
        'tempo_s', 'custo_s', 'walltime', 'note', 'nota', 'definicao', 'definicoes',
        'descricao'}


def load(name, data):
    if name.endswith('.json'):
        return json.loads(data)

    def number(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return x
    return [{k: number(v) for k, v in r.items()}
            for r in csv.DictReader(io.StringIO(data.decode()))]


def walk(a, b, path, out):
    """appends (path, new, reference, relative difference) to out"""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(b) + [k for k in a if k not in b]:
            if k in SKIP:
                continue
            p = '%s/%s' % (path, k)
            if k not in a or k not in b:
                out.append((p, a.get(k, '(absent)'), b.get(k, '(absent)'),
                            math.inf))
            else:
                walk(a[k], b[k], p, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, '%d items' % len(a), '%d items' % len(b),
                        math.inf))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, '%s/%d' % (path, i), out)
    elif (isinstance(a, (int, float)) and isinstance(b, (int, float))
          and not isinstance(a, bool) and not isinstance(b, bool)):
        if a == b or (a != a and b != b):
            return
        r = abs(a - b) / max(abs(a), abs(b))
        if not r < 1e-9:
            out.append((path, a, b, math.inf if r != r else r))
    elif a != b:
        out.append((path, a, b, math.inf))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    verbose = '-v' in sys.argv
    count = {'identical': 0, 'close': 0, 'DIFFERENT': 0, 'missing': 0}
    with tarfile.open(REF) as tar:
        for m in sorted(tar.getmembers(), key=lambda m: m.name):
            if not m.isfile() or (args and not any(a in m.name
                                                   for a in args)):
                continue
            p = os.path.join(ROOT, m.name)
            diff = []
            if not os.path.exists(p):
                state = 'missing'
            else:
                ref = load(m.name, tar.extractfile(m).read())
                walk(load(m.name, open(p, 'rb').read()), ref, '', diff)
                big = max([d[3] for d in diff], default=0.0)
                state = ('identical' if not diff
                         else 'close' if big < 1e-3 else 'DIFFERENT')
            count[state] += 1
            if state != 'identical' or verbose or args:
                print('%-10s %s%s' % (state, m.name, '' if not diff else
                                      '  (%d entries)' % len(diff)))
            if state == 'DIFFERENT' or (verbose and diff):
                for d in sorted(diff, key=lambda d: -d[3])[:5]:
                    print('             %s: %s, reference %s'
                          % (d[0], str(d[1])[:40], str(d[2])[:40]))
    print('%d files: ' % sum(count.values())
          + ', '.join('%d %s' % (n, s) for s, n in count.items() if n))
    sys.exit(1 if count['DIFFERENT'] or count['missing'] else 0)


if __name__ == '__main__':
    main()
