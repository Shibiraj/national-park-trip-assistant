"""
Automated ingestion pipeline for the assistant's knowledge base, built with
dlt (https://dlthub.com/). Pulls every park unit's profile, every "things to
do" write-up, and the currently active alerts from the NPS Open API
(https://www.nps.gov/subjects/developer/api-documentation.htm) and loads them
as tables in a local DuckDB database (data/nps.duckdb). build_index.py reads
from that database to build the retrieval indexes.

Run it once you've got a free API key (instant signup at
https://www.nps.gov/subjects/developer/get-started.htm):

    export NPS_API_KEY=...
    python ingest.py
"""
import os
from pathlib import Path

import dlt
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://developer.nps.gov/api/v1"
DATA_DIR = Path(__file__).parent / "data"
PAGE_SIZE = 50


def _fetch_all(endpoint, extra_params=None):
    api_key = os.environ["NPS_API_KEY"]
    params = {"api_key": api_key, "limit": PAGE_SIZE, "start": 0}
    if extra_params:
        params.update(extra_params)

    while True:
        resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        batch = body["data"]
        if not batch:
            break
        yield from batch
        params["start"] += PAGE_SIZE
        if params["start"] >= int(body["total"]):
            break


# max_table_nesting=0 keeps nested lists/dicts (activities, entranceFees,
# operatingHours, relatedParks, ...) as JSON in a single column instead of
# exploding them into child tables - build_index.py wants them as-is.
@dlt.resource(name="parks", write_disposition="replace", max_table_nesting=0)
def parks():
    yield from _fetch_all("parks")


@dlt.resource(name="thingstodo", write_disposition="replace", max_table_nesting=0)
def thingstodo():
    yield from _fetch_all("thingstodo")


@dlt.resource(name="alerts", write_disposition="replace", max_table_nesting=0)
def alerts():
    yield from _fetch_all("alerts")


@dlt.source(name="nps")
def nps_source():
    return [parks(), thingstodo(), alerts()]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = dlt.pipeline(
        pipeline_name="nps_ingest",
        destination=dlt.destinations.duckdb(str(DATA_DIR / "nps.duckdb")),
        dataset_name="nps_data",
    )
    load_info = pipeline.run(nps_source())
    print(load_info)


if __name__ == "__main__":
    main()
