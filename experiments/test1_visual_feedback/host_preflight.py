"""Check a staged scene on both Pi cameras. Never runs the motion command."""
import argparse
import re
import shlex
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("bundle")
    parser.add_argument("stage", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--host-key-alias")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{16}", args.bundle):
        parser.error("Invalid verified Pi release")
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for root, name in [(args.stage, "plan.json"), (args.stage, "before.jpg"),
                           (Path(__file__).parent, "rule_sort.py"),
                           (args.calibration, "camera_fit.json"), (args.calibration, "canvas_map_probe2.json")]:
            path = root/name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file: {path}")
            archive.add(path, arcname=name, recursive=False)
    ssh = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=5"]
    if args.host_key_alias:
        ssh.append("-oHostKeyAlias="+args.host_key_alias)
    command = f"""
set -eu
cd ~/test1-work-runtime/{args.bundle}
sha256sum -c --quiet MANIFEST.sha256
export PYTHONPATH="$PWD:$PWD/school_pdf"
tmp=$(mktemp -d /dev/shm/dof-check.XXXXXXXX)
trap 'rm -r -- "$tmp"' EXIT
cd "$tmp"
tar xmf -
~/dof-bot/.venv/bin/python rule_sort.py preflight --annotations plan.json --before before.jpg --camera camera_fit.json --canvas-map canvas_map_probe2.json --limit 3 --out results || {{
    tail -1 results/log.jsonl
    exit 2
}}
"""
    subprocess.run([*ssh, "--", args.host, "bash -c "+shlex.quote(command)],
                   input=data.getvalue(), check=True, timeout=40)


if __name__ == "__main__":
    main()
