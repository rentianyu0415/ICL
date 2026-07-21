from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
import re
from pathlib import Path

from .io_utils import require_paths, write_json


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"expected source fragment not found in {path}: {old}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def _rda_member(handle: zipfile.ZipFile) -> str:
    members = [
        name
        for name in handle.namelist()
        if name.endswith("r_rstp_1110_dec_1110.json") and "__MACOSX" not in name and not Path(name).name.startswith("._")
    ]
    if len(members) != 1:
        raise FileNotFoundError(f"expected one RSTP RDA annotation, found {members}")
    return members[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the official ICL THI script from a temporary patched copy")
    parser.add_argument("--icl-repo", required=True, help="Path to the official ICL code")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--rda-zip", required=True, help="Path to the ICL RDA annotation archive")
    parser.add_argument("--retriever-config", required=True)
    parser.add_argument("--retriever-checkpoint", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--output-dir", default="outputs/official_icl_thi")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--xi", type=float, default=0.5)
    parser.add_argument("--lambda-base", type=float, default=0.8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    require_paths(
        icl_repo=args.icl_repo,
        dataset_root=args.dataset_root,
        rda_zip=args.rda_zip,
        retriever_config=args.retriever_config,
        retriever_checkpoint=args.retriever_checkpoint,
        policy_model=args.policy_model,
    )
    output = Path(args.output_dir).resolve()
    work = output / "worktree"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(args.icl_repo, work)
    annotation = output / "r_rstp_1110_dec_1110.json"
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.rda_zip) as handle:
        with handle.open(_rda_member(handle)) as source, annotation.open("wb") as destination:
            shutil.copyfileobj(source, destination)

    annotation_literal = repr(str(annotation))
    _replace(
        work / "datasets" / "rstpreid.py",
        'self.anno_path = "/home/qinyang/projects/ACVPR/RDE_bak/data/data_1110/r_rstp_1110_dec_1110.json"',
        f"self.anno_path = {annotation_literal}",
    )
    _replace(
        work / "datasets" / "bases.py",
        "self.anno_path = '/home/qinyang/projects/ACVPR/RDE_bak/data/data_1110/r_icfg_1110_dec_1110.json'",
        f"self.anno_path = {annotation_literal}",
    )
    _replace(work / "vllm_infer_ICL.py", "tensor_parallel_size = 2", "tensor_parallel_size = 1")

    embed_dir = output / "retriever"
    embed_dir.mkdir(parents=True, exist_ok=True)
    for source, name in ((args.retriever_config, "configs.yaml"), (args.retriever_checkpoint, "best.pth")):
        target = embed_dir / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(Path(source).resolve())

    dataset_root = Path(args.dataset_root).resolve()
    command = [
        sys.executable,
        "vllm_infer_ICL.py",
        "--base_model",
        "RDE",
        "--root_dir",
        str(dataset_root.parent),
        "--embed_model_path",
        str(embed_dir),
        "--source",
        "RSTPReid",
        "--target",
        "RSTPReid",
        "--model_dir",
        str(Path(args.policy_model).resolve()),
        "--lambda",
        str(args.lambda_base),
        "--xi",
        str(args.xi),
        "--round",
        str(args.rounds),
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(work) + os.pathsep + environment.get("PYTHONPATH", "")
    log_path = output / "stdout.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=work, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    rows = re.findall(
        r"\|\s*sims_now-t2i\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        log_text,
    )
    if rows:
        values = [float(value) for value in rows[-1]]
        write_json(
            output / "metrics.json",
            dict(zip(("rank1", "rank5", "rank10", "mAP", "mINP", "rSum"), values)),
        )
    write_json(
        output / "run_manifest.json",
        {"command": command, "worktree": str(work), "stdout": str(log_path), "reference_repo_unmodified": True},
    )
    print(f"Official ICL THI output: {output}")


if __name__ == "__main__":
    main()
