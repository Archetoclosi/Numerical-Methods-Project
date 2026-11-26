"""Command line: python -m nmproj run A1"""
import argparse
import importlib

parser = argparse.ArgumentParser(prog="nmproj")
sub = parser.add_subparsers(dest="command", required=True)
sub.add_parser("run", help="run an experiment and save it in results/").add_argument("step", choices=["A1", "A2", "A3", "A4_tune", "A4", "A5", "A6", "A7", "B1", "B2", "B3", "B4a", "B4b", "B5", "B6", "B7", "A8", "B8"])
args = parser.parse_args()
importlib.import_module(f"nmproj.experiments.{args.step.lower()}").run()
