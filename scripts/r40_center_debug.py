"""排查：为什么居中窗口数量为 0。逐局统计帧类别与窗口通过情况。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r40_seq import L, episode_rows, windows  # noqa: E402


def main():
    dirs = sys.argv[1:] or ['data/r40/dev']
    for d in dirs:
        for jp in sorted(Path(d).glob('m??-r*-s*.json')):
            rows = episode_rows(jp)
            fc = Counter(r['cls'] for r in rows)
            if fc.get('center', 0) == 0 and fc.get('side', 0) == 0:
                continue
            ep = dict(name=Path(jp).stem, n=len(rows), map=rows[0]['map'], route=rows[0]['route'], rows=rows)
            w = windows(ep)
            wc = Counter(x['cls'] for x in w)
            print(json.dumps(dict(ep=ep['name'], frames=dict(fc), windows=dict(wc)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
