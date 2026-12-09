"""Download raw NYC Open Data tables for the Empire Bin model.

Usage (from the data-pipeline directory):
  pipenv run python extract.py pluto-lots              # ~860k tax lots
  pipenv run python extract.py rodent-inspections      # DOHMH inspections (all years)
  pipenv run python extract.py 311-requests            # relevant requests since 2020
  pipenv run python extract.py 311-descriptors [year]  # type and descriptor counts
  pipenv run python extract.py dsny-tonnage            # DSNY monthly tonnage by district
  pipenv run python extract.py all

Output: data/extract/<name>/*.parquet. All columns are saved as text; types are
fixed during transformation. Re-running skips files already downloaded, so an
interrupted run can resume. The small DSNY tonnage table is always downloaded
again, because it gains a month at a time. Set SOCRATA_APP_TOKEN to avoid throttling.
"""

import sys

from app.extractors.pluto import extract_pluto_lots
from app.extractors.rodent import extract_rodent_inspections
from app.extractors.tonnage import extract_dsny_tonnage
from app.extractors.service_requests import (
    extract_311_descriptors,
    extract_311_requests,
)

if __name__ == "__main__":
    arguments = sys.argv[1:] or ["all"]

    if arguments[0] == "311-descriptors":
        year = arguments[1] if len(arguments) == 2 else "2025"

        if len(arguments) > 2:
            sys.exit(__doc__)

        extract_311_descriptors(year)
    elif arguments == ["311-requests"]:
        extract_311_requests()
    elif arguments == ["pluto-lots"]:
        extract_pluto_lots()
    elif arguments == ["rodent-inspections"]:
        extract_rodent_inspections()
    elif arguments == ["dsny-tonnage"]:
        extract_dsny_tonnage()
    elif arguments == ["all"]:
        extract_pluto_lots()
        extract_rodent_inspections()
        extract_311_requests()
        extract_dsny_tonnage()
    else:
        sys.exit(__doc__)
