# bench/plot_json_vs_torch.py
import os
import re
import json
from datetime import datetime

import matplotlib.pyplot as plt


def find_latest_json(res_dir):
    # match: bench_vs_torch_rmsnorm_YYYYMMDD_HHMMSS.json
    pat = re.compile(r"^bench_vs_torch_rmsnorm_\d{8}_\d{6}\.json$")
    files = []
    for name in os.listdir(res_dir):
        if pat.match(name):
            full = os.path.join(res_dir, name)
            files.append((os.path.getmtime(full), full))
    if not files:
        raise FileNotFoundError(f"No matching json report found in {res_dir}")
    files.sort(key=lambda x: x[0], reverse=True)
    return files[0][1]


def shape_tag(shape_list):
    # [8192, 1024] -> 8192x1024
    return "x".join(str(int(x)) for x in shape_list)


def plot_one(out_dir, wflag, shape_list, rows):
    bs = [r["block_size"] for r in rows]
    speedup = [r["speedup"] for r in rows]
    ours_ms = [r["ours_ms"] for r in rows]
    torch_ms = [r["torch_ms"] for r in rows]

    st = shape_tag(shape_list)

    # Speedup plot
    plt.figure()
    plt.plot(bs, speedup, marker="o")
    plt.xlabel("block_size")
    plt.ylabel("speedup (torch / ours)")
    plt.title(f"Speedup vs block_size | weight={wflag} | shape={tuple(shape_list)}")
    plt.grid(True)
    out_path = os.path.join(out_dir, f"speedup_weight{wflag}_{st}.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()

    # Time plot
    plt.figure()
    plt.plot(bs, ours_ms, marker="o", label="ours (ms)")
    plt.plot(bs, torch_ms, marker="o", label="torch (ms)")
    plt.xlabel("block_size")
    plt.ylabel("time (ms)")
    plt.title(f"Time vs block_size | weight={wflag} | shape={tuple(shape_list)}")
    plt.grid(True)
    plt.legend()
    out_path = os.path.join(out_dir, f"time_weight{wflag}_{st}.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def main():
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    res_dir = os.path.join(script_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    # Create a per-run subfolder: bench/res/plot_json_vs_torch_YYYYMMDD_HHMMSS/
    base_name = os.path.splitext(os.path.basename(script_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_name = f"{base_name}_{timestamp}"
    out_dir = os.path.join(res_dir, run_dir_name)
    os.makedirs(out_dir, exist_ok=True)

    latest_json = find_latest_json(res_dir)
    with open(latest_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    for wflag, key in [(True, "weight_true"), (False, "weight_false")]:
        for entry in payload["results"][key]:
            plot_one(out_dir, wflag, entry["shape"], entry["rows"])

    print(f"[ok] parsed: {latest_json}")
    print(f"[ok] wrote plots into: {out_dir}")


if __name__ == "__main__":
    main()