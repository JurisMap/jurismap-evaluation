"""Figure 2, panel (b): a fictitious notice placed on the map by the assistant (local v2.7 server).

A fictitious infraction notice (insufficient coverage of technical reserves by an invented insurer; every name
and number in it is invented) is uploaded once to a local v2.7 server, as the A4 and A6 runs upload a case:
its text as a .txt file under a neutral name, then the uploaded case read back. The server compresses the
notice, embeds it, projects it onto the served map (data/v2/rebuild_20261009) and pre-selects the 10 most
similar decisions. One upload: a model call for the compression and two embeddings (approved by the author,
2027-01-01; a first upload of the smoke tests' fictitious notice was discarded because the paper describes
this one). The response is stored, so `--offline` rebuilds the figure's file from it without a call.

Outputs:
  results/fig2_notice.txt      the text uploaded (the notice's paragraphs as the .docx holds them)
  results/fig2_example.json    the notice's position, its 10 pre-selected decisions (most similar first,
                               with their outcome), the region drawn in panel (b) and the upload's cost
  data/v2/fig2/upload_response.json, data/v2/fig2/server_<time>/   the server's response and logs
"""

from __future__ import annotations

import argparse
import html
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from jm_eval.io import latest_artefact_path, load_config, new_artefact_path, resolve
from jm_eval.manifest import RunManifest, git_state
from jm_eval.server import LocalServer, record_cost

SCRIPT = "103_fig2_example"
NOTICE = "Case Examples/auto_de_infracao_exemplo_RES_CMN_4444_INSUF_RESERVAS.docx"   # in config/paths.yaml paper_folder
UPLOAD_NAME = "auto_de_infracao.txt"                                # as the A4 and A6 uploads
PATHS = ("/API_upload_case", "/API_get_uploaded_case_data")
SYSTEM = {"tag": "v2.7", "sha": "c2980b8c86346d83c10ff28effc028b5be7311b3"}     # config/a6_latency_cost.yaml
MAP_COORDS = "data/v2/rebuild_20261009/coords_v2.npy"
MAP_HASHES = "data/v2/rebuild_20261009/hashes_v2.txt"
LABELS = "data/labels/a1_silver_labels_5.parquet"
PAD = 0.25            # panel (b): the box around the notice and its 10 decisions, widened by this share on each side


def docx_text(path: Path) -> str:
    """The paragraphs of a .docx, one per line (line breaks and tabs inside a paragraph kept)."""
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    lines = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        p = re.sub(r"<w:br\s*/>", "<w:t>\n</w:t>", re.sub(r"<w:tab\s*/>", "<w:t>\t</w:t>", p))
        lines.append(html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, flags=re.S))))
    return "\n".join(lines).strip() + "\n"


def upload(text: str, run_dir: Path) -> tuple[dict, dict]:
    with LocalServer(run_dir) as server:
        r1 = server.session.post(server.url(PATHS[0]), files={"case_file": (UPLOAD_NAME, text.encode("utf-8"), "text/plain")},
                                 timeout=600)
        r1.raise_for_status()
        r2 = server.session.get(server.url(PATHS[1]), timeout=300)
        r2.raise_for_status()
        records = [server.eval_log(r.headers["X-Eval-Request-Id"]) for r in (r1, r2) if "X-Eval-Request-Id" in r.headers]
    calls = [c for rec in records for c in rec.get("llm_calls") or []]
    usage = {"cost_usd": round(sum(record_cost(rec) for rec in records), 6), "model_calls": len(calls),
             "models": sorted({c.get("model") for c in calls if c.get("model")}),
             "errors": [e for rec in records for e in rec.get("errors") or []]}
    return r2.json(), usage


def build(response: dict) -> dict:
    """The figure's file from the server's response, checked against the map and labels the figure draws."""
    xy = np.load(resolve(MAP_COORDS))
    hashes = resolve(MAP_HASHES).read_text(encoding="utf-8").split()
    pos = {h: xy[i] for i, h in enumerate(hashes)}
    sim = response["similar_cases"]
    pre = list(sim["filtered_data_ids"])
    if len(pre) != 10 or len(set(pre)) != 10:
        raise ValueError(f"expected 10 distinct pre-selected decisions, got {pre}")
    served = np.column_stack([sim["embeddings_2D"]["x"], sim["embeddings_2D"]["y"]])
    mapped = np.array([pos[h] for h in pre])
    if not np.allclose(served, mapped, atol=1e-4):
        raise ValueError("the server's coordinates of the pre-selected decisions differ from coords_v2.npy: not the same map")
    notice = [float(response["embeddings_2D"]["x"][0]), float(response["embeddings_2D"]["y"][0])]
    pts = np.vstack([mapped, notice])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    side = span.max() * (1 + 2 * PAD)                 # a square box, centred on the points' bounding box
    centre = (lo + hi) / 2
    region = [centre[0] - side / 2, centre[0] + side / 2, centre[1] - side / 2, centre[1] + side / 2]
    labels = pd.read_parquet(resolve(LABELS), columns=["acordao_hash", "outcome"]).set_index("acordao_hash")["outcome"]
    similarity = sim.get("similarity") or [None] * 10
    inside = int(((xy[:, 0] >= region[0]) & (xy[:, 0] <= region[1]) & (xy[:, 1] >= region[2]) & (xy[:, 1] <= region[3])).sum())
    outcomes = [labels[h] for h in pre]
    return {
        "notice_xy": notice,
        "preselected": pre,
        "preselected_detail": [{"acordao_hash": h, "similarity": s, "outcome": o, "xy": [float(v) for v in pos[h]]}
                               for h, s, o in zip(pre, similarity, outcomes)],
        "preselected_outcomes": {k: int(v) for k, v in pd.Series(outcomes).value_counts().sort_index().items()},
        "region": [float(v) for v in region],
        "decisions_in_region": inside,
        "region_rule": f"square box around the notice and its 10 decisions, widened by {PAD:.0%} of the larger side on each side",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="rebuild results/fig2_example.json from the stored response (no call)")
    args = ap.parse_args()
    work = resolve(load_config("paths")["data"]["v2"]) / "fig2"
    results = resolve(load_config("paths")["results"])
    response_path = work / "upload_response.json"
    backend = git_state(resolve(load_config("paths")["repos"]["backend"]))
    with RunManifest(SCRIPT, results, params={"offline": args.offline, "system": SYSTEM, "upload_name": UPLOAD_NAME,
                                              "paths": list(PATHS), "pad": PAD, "backend": backend}) as run:
        if args.offline:
            response = json.loads(response_path.read_text(encoding="utf-8"))
            meta = json.loads(latest_artefact_path(results / "fig2_example.json").read_text(encoding="utf-8"))["upload"]
            run.add_input(response_path)
        else:
            if backend.get("sha") != SYSTEM["sha"] or backend.get("dirty"):
                raise SystemExit(f"the backend must be at {SYSTEM['tag']} ({SYSTEM['sha'][:7]}) with no uncommitted change; it is at {backend}")
            source = Path(load_config("paths")["paper_folder"]).expanduser() / NOTICE
            run.add_input(source)
            text = docx_text(source)
            work.mkdir(parents=True, exist_ok=True)
            run_dir = work / f"server_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
            response, usage = upload(text, run_dir)
            if usage["errors"]:
                raise SystemExit(f"the upload logged errors: {usage['errors']}")
            notice_path = new_artefact_path(results / "fig2_notice.txt")       # written once the upload has succeeded
            notice_path.write_text(text, encoding="utf-8")
            run.add_output(notice_path, "fictitious notice uploaded for Figure 2 (b)")
            response_path.write_text(json.dumps(response, ensure_ascii=False, indent=1), encoding="utf-8")
            run.add_output(response_path, "server response to the Figure 2 upload")
            meta = {"system": SYSTEM, "notice_file": notice_path.name, "upload_name": UPLOAD_NAME,
                    "uploaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **usage}
        out = {"description": "A fictitious infraction notice uploaded to the assistant (v2.7): its position on the served "
                              "map and the 10 decisions the upload pre-selects (Figure 2, panel b).",
               **build(response), "upload": meta}
        out_path = new_artefact_path(results / "fig2_example.json")
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        run.add_output(out_path)
        run.data["summary"] = {"preselected_outcomes": out["preselected_outcomes"], "decisions_in_region": out["decisions_in_region"],
                               "cost_usd": meta.get("cost_usd")}
        print(json.dumps(run.data["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
