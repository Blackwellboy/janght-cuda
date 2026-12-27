"""CPU only. A restart from another directory must load the same files."""
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    (home / "libds41j.so").touch()
    serve = home / "cargo-target/release/janght-serve"
    serve.parent.mkdir(parents=True)
    serve.write_text("""#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in
        --pack|--tokenizer) realpath "$2" >> "$HOME/paths"; shift ;;
    esac
    shift
done
""")
    serve.chmod(0o755)
    env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp,
               DS41J_STATE_DIR=tmp, DS41J_PACKS_ROOT=tmp)
    first, second = home / "first pack", home / "next"
    for folder in (first, second):
        folder.mkdir()
        (folder / "rank0.ds41j").touch()
        (folder / "tokenizer.json").touch()
    for name in ("janght-spark", "janght-rtxpro"):
        for arg in ("--pack", "--model"):
            for cwd, args in [(first, ["start", "--foreground", "--profile", "1x-1.4",
                                      arg, "rank0.ds41j", "--tokenizer", "tokenizer.json"]),
                              (second, ["restart"]), (first, ["restart"])]:
                run = subprocess.run(["bash", root / "scripts" / name, *args], cwd=cwd,
                                     env=env, capture_output=True, text=True, timeout=6)
                assert run.returncode == 0, run.stderr
                paths = home / "paths"
                assert paths.read_text().splitlines() == [str(first / leaf) for leaf in
                    ("rank0.ds41j", "tokenizer.json")], (name, arg, args[0])
                paths.unlink()

# A restart must also choose the same profile, worker files and word tables as the start.
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    scripts = home / "repo/engines/ds41j/scripts"
    shutil.copytree(root / "scripts", scripts)
    (home / "repo/scripts").mkdir()
    (home / "repo/scripts/discover_sparks.sh").touch()
    tools = {"nvidia-smi": "printf '0\\n1\\n'", "curl": "exit 0",
             # The worker of the other Spark: note the pack it is asked to load.
             "ssh": """echo "${!#}" >> "$HOME/remote"
case "${!#}" in *--pack*) grep -oE -- '--pack [^ ]+' <<< "${!#}" >> "$HOME/seen" ;; esac""",
             "cargo-target/release/janght-serve": """echo "$*" | grep -oE -- '--(pack|world-size) [^ ]+' >> "$HOME/seen"
echo "$LD_LIBRARY_PATH" > "$HOME/libs"
echo "tables ${DS41J_ENGRAM_DIR:-}" >> "$HOME/seen\""""}
    for name, body in tools.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("#!/bin/bash\n" + body + "\n")
        (home / name).chmod(0o755)
    for name in ("libds41j.so", "ds41j_worker", "packs/rank0.ds41j", "packs/rank1.ds41j", "tokenizer.json",
                 "default/janght30-tp2/rank0.ds41j", "default/janght14-tp2/rank0.ds41j",
                 "JANGHT1.4/tokenizer.json", "JANGHT3.0/tokenizer.json",
                 *(f"models/{d}engram/model-000{n}-of-00048.safetensors" for d in ("", "HF/") for n in (47, 48))):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("x")
    env = dict(HOME=tmp, PATH=f"{tmp}:/usr/bin:/bin", DS41J_BUILD_DIR=tmp, DS41J_STATE_DIR=tmp,
               DS41J_PACKS_ROOT=f"{tmp}/default")
    (home / "elsewhere").mkdir()
    toolkit = home / "toolkit"
    (toolkit / "lib64").mkdir(parents=True)
    env["DS41J_CUDA_ROOT"] = str(toolkit)
    failed = []
    try:  # Files in this folder now get rw for the group, whatever the umask says.
        os.setxattr(home, "system.posix_acl_default", struct.pack("<I" + "HHI" * 3, 2, *(
            v for tag, perm in ((1, 7), (4, 7), (32, 5)) for v in (tag, perm, 0xFFFFFFFF))))
    except OSError:
        print("no ACLs here: checked with the umask only")
    for what, name, cwd, args in [
            ("automatic profile", "janght-rtxpro", "JANGHT1.4", ["--model", "../JANGHT3.0"]),
            ("worker files", "janght-spark", ".", ["--profile", "2x-3.0", "--peer", "fake", "--peers", "a:1,b:1",
                                                   "--pack", "packs/rank0.ds41j", "--tokenizer", "tokenizer.json"]),
            ("word tables", "janght-spark", ".", ["--profile", "1x-1.4", "--pack", "packs/rank0.ds41j",
                                                  "--model", "models/HF", "--engram-dir", "models/engram"])]:
        seen = []
        for folder, command in ((cwd, ["start", "--foreground", *args]), (cwd, ["restart"]), ("elsewhere", ["restart"]),
                                ("elsewhere", ["restart", "relative"])):
            # Relative paths from the environment belong to the folder of the restart.
            paths = {k: os.path.relpath(v, home / folder) for k, v in env.items() if k.startswith("DS41J_")}
            run = subprocess.run(["bash", scripts / name, *command[:1 if command[0] == "restart" else None]],
                                 cwd=home / folder, env=env | paths if command[-1] == "relative" else env,
                                 capture_output=True, text=True, timeout=20, umask=0o002)
            assert run.returncode == 0, (what, command, run.stdout, run.stderr)
            if name == "janght-spark":
                dirs = (home / "libs").read_text().strip().split(":")
                assert (home / cwd / dirs[1]).resolve() == toolkit / "lib64", (what, folder, command, dirs)
            seen.append((home / "seen").read_text().replace("/elsewhere/..", ""))
            (home / "seen").unlink()
            assert (home / ".last_start_args.dir").stat().st_mode & 0o777 == 0o600, "only the owner may change the folder"
        (home / ".last_peer").unlink(missing_ok=True)
        if len(set(seen)) != 1:
            failed.append((what, seen))
    assert not failed, failed

    # Relative paths from the environment mean the other Spark's own folder there, after a restart too.
    (home / "remote").unlink(missing_ok=True)
    paths = dict(DS41J_BUILD_DIR=".", DS41J_STATE_DIR=".", DS41J_PACKS_ROOT="default", DS41J_ENGRAM_DIR="models/engram")
    paths["DS41J_CUDA_ROOT"] = "toolkit"
    remote = []
    for command in (["start", "--foreground", "--profile", "2x-3.0", "--peer", "fake", "--peers", "a:1,b:1"], ["restart"]):
        run = subprocess.run(["bash", scripts / "janght-spark", *command], cwd=home, env=env | paths,
                             capture_output=True, text=True, timeout=20)
        assert run.returncode == 0, (command, run.stdout, run.stderr)
        sent = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}", "ID", (home / "remote").read_text()).splitlines()
        remote.append([line for line in sent if " start " in line])
        (home / "remote").unlink()
    assert remote[0] and "DS41J_ENGRAM_DIR=models/engram" in remote[0][0], remote
    assert ":toolkit/lib64:" in remote[0][0], remote
    assert remote[0] == remote[1], remote
print("restart paths passed")
