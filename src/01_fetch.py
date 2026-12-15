"""NYC 311 Service Requests (NYC Open Data, Socrata API) 에서 Street Condition 민원을 받아 CSV 로 저장.

- 출처: https://data.cityofnewyork.us/resource/erm2-nwe9  (토큰 없이 사용, 페이지당 50,000건)
- 기간: --start - --end (created_date 기준). 상태는 받을 때 거르지 않고 정제 단계(02)에서 거른다.
- 코드 출처: 직접 작성.

사용: python src/01_fetch.py --start 2024-01-01 --end 2026-11-30 --out data/raw/street_condition.csv
"""
import argparse
import csv
import sys
import time
import requests

BASE = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
FIELDS = ["unique_key", "created_date", "closed_date", "agency", "agency_name", "complaint_type", "descriptor",
          "status", "resolution_description", "resolution_action_updated_date", "borough", "incident_zip",
          "community_board", "open_data_channel_type", "latitude", "longitude"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--complaint", default="Street Condition")
    ap.add_argument("--out", default="data/raw/street_condition.csv")
    ap.add_argument("--page", type=int, default=50000)
    a = ap.parse_args()
    where = f"complaint_type='{a.complaint}' AND created_date between '{a.start}T00:00:00' and '{a.end}T23:59:59'"
    n, offset = 0, 0
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        while True:
            params = {"$select": ",".join(FIELDS), "$where": where, "$order": "unique_key", "$limit": a.page, "$offset": offset}
            for i in range(4):
                r = requests.get(BASE, params=params, timeout=300)
                if r.status_code == 200:
                    break
                time.sleep(5 * (i + 1))
            r.raise_for_status()
            rows = r.json()
            for x in rows:
                w.writerow({k: x.get(k, "") for k in FIELDS})
            n += len(rows)
            print(f"{offset + len(rows):>8,} rows", file=sys.stderr, flush=True)
            if len(rows) < a.page:
                break
            offset += a.page
    print(f"saved {n:,} rows -> {a.out}")


if __name__ == "__main__":
    main()
