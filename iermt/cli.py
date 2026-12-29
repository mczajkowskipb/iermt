"""Command line: iermt fit | update | predict | rules. Model files are pickles: open only your own."""
import argparse
import sys
import joblib
import pandas as pd
from .api import IERMTStream


def table(path, target=None, group=None):
    d = pd.read_csv(path)
    y = d.pop(target) if target else None
    g = d.pop(group) if group else None
    return d, y, g


def main(argv=None):
    p = argparse.ArgumentParser(prog="iermt", description=__doc__)
    s = p.add_subparsers(dest="command", required=True)
    for name, text in (("fit", "fit the first block"), ("update", "update a model with a further labelled block")):
        q = s.add_parser(name, help=text)
        q.add_argument("csv"); q.add_argument("model"); q.add_argument("--target", default="target"); q.add_argument("--group")
        if name == "fit":
            q.add_argument("--mode", default="persistent_replay"); q.add_argument("--seed", type=int, default=42001)
    q = s.add_parser("predict"); q.add_argument("model"); q.add_argument("csv")
    q = s.add_parser("rules"); q.add_argument("model")
    a = p.parse_args(argv)
    if a.command in ("fit", "update"):
        x, y, g = table(a.csv, a.target, a.group)
        m = IERMTStream(a.mode, random_state=a.seed) if a.command == "fit" else joblib.load(a.model)
        joblib.dump(m.partial_fit(x, y, None if g is None else g.to_numpy()), a.model)
    elif a.command == "predict":
        pd.DataFrame({"prediction": joblib.load(a.model).predict(pd.read_csv(a.csv))}).to_csv(sys.stdout, index=False)
    else:
        print(joblib.load(a.model).export_rules())


if __name__ == "__main__":
    main()
