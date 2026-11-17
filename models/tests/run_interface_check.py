"""Verify real-data orchestration with dummy models, not project-model quality."""
import argparse
import logging
from datetime import date
from pathlib import Path
from unittest.mock import patch

import models.main as pipeline
from models.tests.test_main import ComplaintDouble, RodentDouble


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, default=pipeline.DEFAULT_FINAL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-lots", type=int, default=5000)
    args = parser.parse_args()
    output = args.output_dir or args.final_dir.parent / "model-results" / "interface_check"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with patch.object(pipeline, "ComplaintForecaster", ComplaintDouble), patch.object(
            pipeline, "RatActivityForecaster", RodentDouble):
        pipeline.main(args.final_dir, pipeline.DEFAULT_STATIC,
                      (date(2020, 12, 1), date(2025, 9, 1), date(2025, 12, 1)),
                      date(2026, 6, 1),
                      output_dir=output, max_lots=args.max_lots,
                      run_label="Interface check - dummy baselines, not project model scores")
