"""Copy trial trees to this workstation and retire only verified, inactive Pi videos."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

# The remote side checks completion, freshness, file identity and bytes again.
RETIRE = """
import hashlib, json, re, sys, time
from pathlib import Path
count = total = 0
for name, expected in json.load(sys.stdin).items():
    if not re.fullmatch(r'rule-sort[.][a-zA-Z0-9_-]+/results/(wrist/)?frames[.]mjpeg', name):
        continue
    video = Path(name)
    if not video.is_file() or video.resolve() != Path.cwd()/video:
        continue
    root = Path(video.parts[0])/'results'
    log = root/'log.jsonl'
    if not log.is_file() or time.time()-max(log.stat().st_mtime, video.stat().st_mtime)<600:
        continue
    if json.loads(log.read_text().splitlines()[-1])['event'] not in ('result','stopped'):
        continue
    with video.open('rb') as source:
        before = video.stat()
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1048576), b''):
            digest.update(block)
    if digest.hexdigest() != expected or video.stat() != before:
        continue
    video.with_suffix('.mjpeg.sha256').write_text(expected+'  frames.mjpeg'+chr(10))
    video.unlink()
    total += before.st_size
    count += 1
print(json.dumps(dict(videos=count, bytes_freed=total)))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--host-key-alias")
    parser.add_argument("--retire", action="store_true")
    args = parser.parse_args()
    archive = args.archive.resolve()
    archive.mkdir(parents=True, exist_ok=True)
    ssh = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=5"]
    if args.host_key_alias:
        ssh.append("-oHostKeyAlias="+args.host_key_alias)
    subprocess.run(["rsync", "-rt", "--partial", "--include=/rule-sort.*/",
                    "--include=/rule-sort.*/***", "--exclude=*", "-e", shlex.join(ssh),
                    "--", args.host+":test1-work-runtime/", str(archive)+"/"], check=True)
    receipts = {}
    for video in archive.glob("rule-sort.*/results/**/frames.mjpeg"):
        if video.resolve() != video or not video.is_file():
            continue
        root = archive / video.relative_to(archive).parts[0] / "results"
        if not (root/"log.jsonl").is_file() or not video.with_suffix(".jsonl").is_file():
            continue
        with video.open("rb") as stream:
            receipts[str(video.relative_to(archive))] = hashlib.file_digest(stream, "sha256").hexdigest()
    tmp = archive / "video-checksums.tmp"
    tmp.write_text(json.dumps(receipts, indent=2))
    tmp.replace(archive / "video-checksums.json")
    print("Local recordings with indexes:", len(receipts), flush=True)
    if args.retire:
        subprocess.run([*ssh, "--", args.host, "cd ~/test1-work-runtime && python3 -c "+shlex.quote(RETIRE)],
                       input=json.dumps(receipts), text=True, check=True)


if __name__ == "__main__":
    main()
