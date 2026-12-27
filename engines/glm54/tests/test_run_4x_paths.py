"""Check worker arguments after the second shell parses the launch command."""
from pathlib import Path
import subprocess
import tempfile

script = Path(__file__).resolve().parents[1] / "scripts/run_4x_spark.sh"
errors = []
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for name, body in {
        "ssh": 'exec bash -c "${!#}"',
        "pkill": "exit 0", "sleep": "exit 0",
        "glm54_serve": r'''printf '%s\n' "$@" > "$HOME/args0"''',
        "glm54_worker": r'''args=("$@")
while [[ $# -gt 1 && $1 != --rank ]]; do shift; done
[[ $2 == [123] ]] || exit 1
printf '%s\n' "${args[@]}" > "$HOME/args$2"''',
    }.items():
        (root / name).write_text("#!/bin/bash\n" + body + "\n")
        (root / name).chmod(0o700)

    for name, draft in (("plain", True), ("my pack", True), ("no draft", False), ("pack $copy", True)):
        pack = root / name
        pack.mkdir()
        for rank in range(4):
            (root / f"args{rank}").unlink(missing_ok=True)
            (pack / f"rank{rank}.glm54").touch()
            if draft:
                (pack / f"dflash2_rank{rank}.glm54").touch()
        env = dict(PATH=f"{folder}:/usr/bin:/bin", HOME=folder, GLM54_BIN_DIR=folder,
                   GLM54_PACK_DIR=str(pack), GLM54_TOKENIZER=str(pack / "tokenizer.json"))
        result = subprocess.run(["bash", script], env=env, cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        for rank in range(4):
            args = (root / f"args{rank}").read_text().splitlines()
            assert ("--dflash2" in args) == draft, (rank, args)
            for flag, prefix in (("--pack", ""), ("--dflash2", "dflash2_")):
                if flag == "--dflash2" and not draft:
                    continue
                if args[args.index(flag) + 1] != str(pack / f"{prefix}rank{rank}.glm54"):
                    errors.append((name, rank, flag))
assert not errors, errors
print("All four ranks received their pack and optional draft paths intact")
