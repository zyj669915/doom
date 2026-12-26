"""按用途启动本地观察界面或真实引擎转向验收。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'code' / 'rounds'
VIEWER = EXPERIMENTS / '2026-12-07-fly-brain-live' / 'brain_live.py'
TURNING_CHECK = EXPERIMENTS / '2026-12-07-r17-interface-repair' / 'r20_live_turn_check.py'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    view = subcommands.add_parser('view', help='打开具名神经元观察界面')
    view.add_argument('--mode', choices=('biological', 'bci'), default='biological')

    verify = subcommands.add_parser('verify-turning', help='运行真实 ViZDoom 转向对照')
    verify.add_argument('--suite', choices=('all', 'optics', 'closed-loop'), default='all')
    verify.add_argument('--output', type=Path, help='未存在的输出目录。相对路径从项目根目录解析')

    args = parser.parse_args(argv)
    if args.command == 'view':
        entry = VIEWER
        forwarded = ['--drive', 'named', '--mode', args.mode]
    else:
        entry = TURNING_CHECK
        if args.output is None:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%fZ')
            output = ROOT / 'runs' / 'visual-turning' / stamp
        else:
            output = (ROOT / args.output).resolve()
        if output.exists():
            parser.error(f'请选择未存在的输出目录：{output}')
        print(f'验收输出：{output}', flush=True)
        forwarded = [str(output), '--suite', args.suite]

    if not entry.is_file():
        parser.error(f'实验入口缺失：{entry}')
    return subprocess.run([sys.executable, '-B', str(entry), *forwarded], cwd=ROOT, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
