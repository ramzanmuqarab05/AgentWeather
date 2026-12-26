"""Run the LangGraph agent graph once (hourly, right after the feature pipeline).

    python -m agentweather.run_agents [--force-report]
"""
from __future__ import annotations

import argparse
import json
import logging

from .agents.graph import run_graph


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true", help="write a weather report even if one exists today")
    a = ap.parse_args()
    print(json.dumps(run_graph(force_report=a.force_report), indent=2, default=str))


if __name__ == "__main__":
    main()
