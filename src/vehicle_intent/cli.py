"""Command line: prepare-data | train | recalibrate | evaluate | predict | export-onnx | benchmark."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vehicle-intent")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare-data"); a.add_argument("--csv"); a.add_argument("--unseen-ood-csv")
    a.add_argument("--out", default="data/processed"); a.add_argument("--seed", type=int, default=13)

    a = sub.add_parser("train"); a.add_argument("--backend", choices=["sklearn", "transformer"], default="transformer")
    a.add_argument("--data-dir", default="data/processed"); a.add_argument("--out", required=True)
    a.add_argument("--model-name", default="distilbert-base-uncased"); a.add_argument("--epochs", type=int, default=6)
    a.add_argument("--batch-size", type=int, default=32); a.add_argument("--lr", type=float, default=5e-5)
    a.add_argument("--max-len", type=int, default=32); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--no-maha", action="store_true")

    a = sub.add_parser("evaluate"); a.add_argument("--artifact", required=True)
    a.add_argument("--data-dir", default="data/processed"); a.add_argument("--report-dir", required=True)

    a = sub.add_parser("predict"); a.add_argument("--artifact", required=True); a.add_argument("texts", nargs="+")

    a = sub.add_parser("export-onnx"); a.add_argument("--artifact", required=True); a.add_argument("--out", required=True)
    a.add_argument("--data-dir", default="data/processed")

    a = sub.add_parser("recalibrate"); a.add_argument("--artifact", required=True)
    a.add_argument("--data-dir", default="data/processed"); a.add_argument("--target-risk", type=float, default=0.01)
    a.add_argument("--target-ood-leak", type=float, default=0.01); a.add_argument("--no-pood-gate", action="store_true")

    a = sub.add_parser("benchmark"); a.add_argument("--artifact", required=True); a.add_argument("--n", type=int, default=300)

    args = p.parse_args(argv)
    from . import pipeline as P
    from .engine import IntentEngine

    if args.cmd == "prepare-data":
        sets = P.prepare_data(args.out, args.csv, args.unseen_ood_csv, args.seed)
        print({k: len(v) for k, v in sets.items()})
    elif args.cmd == "train":
        sets = P.load_prepared(args.data_dir)
        if args.backend == "sklearn":
            P.train_sklearn(sets, args.out, seed=args.seed, use_maha=not args.no_maha)
        else:
            from .training import train_transformer
            train_transformer(sets, args.out, model_name=args.model_name, epochs=args.epochs,
                              batch_size=args.batch_size, lr=args.lr, max_len=args.max_len,
                              seed=args.seed, use_maha=not args.no_maha)
        print(f"saved -> {args.out}")
    elif args.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(IntentEngine.load(args.artifact), P.load_prepared(args.data_dir), args.report_dir)
        print(open(f"{args.report_dir}/report.md").read())
    elif args.cmd == "predict":
        eng = IntentEngine.load(args.artifact)
        for t in args.texts:
            print(json.dumps({"input": t, **eng.predict(t)}, ensure_ascii=False))
    elif args.cmd == "export-onnx":
        from .export import export_and_calibrate
        export_and_calibrate(args.artifact, args.out, P.load_prepared(args.data_dir))
        print(f"saved -> {args.out}")
    elif args.cmd == "recalibrate":
        eng = P.recalibrate(args.artifact, P.load_prepared(args.data_dir), target_selective_risk=args.target_risk,
                            target_ood_leak=args.target_ood_leak, use_pood_gate=not args.no_pood_gate)
        print(json.dumps(eng.cal.to_json(), indent=2))
    elif args.cmd == "benchmark":
        from .evaluate import benchmark_latency
        eng = IntentEngine.load(args.artifact)
        print(json.dumps(benchmark_latency(eng, ["yes i do own a honda civic", "what do you mean by vehicle", "no i only have a bike"], n=args.n), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
