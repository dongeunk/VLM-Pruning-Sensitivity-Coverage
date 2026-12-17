"""Verify portable publication aggregate tables with the Python standard library."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

BENCHMARKS = ("POPE", "GQA", "TextVQA")


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def near(a, b):
    return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=0)


def verify(root):
    table=rows(root/"FINAL_PERFORMANCE.csv")
    scored={(r["evaluation"],r["budget"],r["method"]):r for r in table}
    check(len(table) == len(scored) == 36, "Expected 36 unique performance rows")
    for r in table:
        full=scored[r["evaluation"],r["budget"],"Full"]
        check(near(r["avg_rel"],sum(float(r[b])/float(full[b]) for b in BENCHMARKS)/3), "Invalid Avg. Rel.")
    contrasts=rows(root/"FOCAL_BOOTSTRAP.csv")
    check(len(contrasts)==48,"Expected 48 focal contrasts")
    for r in contrasts:
        a,b=[scored["corrected",r["budget"],r[k]] for k in ("method","comparison_method")]
        d=100*(float(a[r["metric"]])-float(b[r["metric"]]))
        check(near(d,r["difference_pp"]) and r["bootstrap_replicates"]=="10000" and r["seed"]=="42"
              and float(r["ci_lower_pp"]) <= float(r["ci_upper_pp"]),"Invalid contrast point or interval metadata")
    spatial=rows(root/"BASE_TILE_AGGREGATES.csv")
    check(len(spatial)==48,"Expected 48 spatial groups")
    for r in spatial:
        bc,tc,bs,ts=[int(r[k]) for k in ("base_eligible","tile_eligible","base_selected","tile_selected")]
        check(near(r["base_candidate_share"],bc/(bc+tc)) and near(r["base_selected_share"],bs/(bs+ts))
              and near(r["tile_selected_share"],ts/(bs+ts)) and near(r["base_retention"],bs/bc)
              and near(r["tile_retention"],ts/tc),"Invalid spatial denominator")
    timing=rows(root/"INDEPENDENT_EFFICIENCY_SUMMARY.csv")
    unique=Counter((r["benchmark"],r["stratum"]) for r in timing)
    check(len(timing)==102 and len(unique)==6 and all(n==17 for n in unique.values())
          and sum(int(r["available_measured"]) for r in timing)==306,"Invalid independent coverage")
    for r in timing:
        full=next(s for s in timing if s["benchmark"]==r["benchmark"] and s["stratum"]==r["stratum"] and s["method"]=="Full")
        check(near(r["matched_full_speedup"],float(full["e2e_median_seconds"])/float(r["e2e_median_seconds"]))
              and float(r["e2e_min_seconds"])<=float(r["e2e_median_seconds"])<=float(r["e2e_max_seconds"]),
              "Invalid request speedup/range")
    print("PASS: 36 performance rows, 48 contrasts, 48 spatial groups, 306 independent repeats")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    args=parser.parse_args()
    verify(args.results)

