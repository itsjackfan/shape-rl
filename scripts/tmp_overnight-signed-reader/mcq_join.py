"""Reader file for a merged folder: the saved reads of the first cohort as they are, plus the reads of a later cohort's prefixes.
The fitting side then enters every map exactly as it did when the candidate was locked.
  mcq_join.py --first PT --all PT --output PT
"""
import argparse
from pathlib import Path

import torch


def main(args):
    first, later = torch.load(args.first, weights_only=False), torch.load(args.all, weights_only=False)
    have = set(first['pid'])
    new = [i for i, p in enumerate(later['pid']) if p not in have]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(first, pid=first['pid'] + [later['pid'][i] for i in new], probs=torch.cat([first['probs'], later['probs'][new]]),
                    value=torch.cat([first['value'], later['value'][new]])), args.output)
    print(dict(first=len(first['pid']), added=len(new)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('first', 'all', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
