#!/usr/bin/env python3
"""Launch the Dagster webserver for the DSPy optimization pipeline.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --port 3001
    python scripts/run_pipeline.py --host 0.0.0.0

This starts the Dagster UI at http://localhost:3000 where you can
materialize assets, monitor runs, and inspect metadata.
"""

import argparse
import logging
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="Host to bind the webserver to (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=3000,
        help="Port to run the webserver on (default: 3000)",
    )
    args = parser.parse_args()

    logger.info("Starting Dagster webserver on %s:%d", args.host, args.port)
    logger.info("Pipeline module: src.pipeline")

    cmd = [
        sys.executable, "-m", "dagster", "dev",
        "-m", "src.pipeline",
        "--host", args.host,
        "--port", str(args.port),
    ]

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        logger.info("Shutting down Dagster webserver")
    except subprocess.CalledProcessError as e:
        logger.error("Dagster exited with code %d", e.returncode)
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
