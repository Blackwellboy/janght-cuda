"""The fleet must use the selected interpreter, or the one found on rank zero."""
from pathlib import Path
import subprocess
import tempfile

launcher = Path(__file__).resolve().parents[1] / "musespark"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    ssh = root / "ssh"
    ssh.write_text(r"""#!/bin/bash
rank=${@: -2:1}
printf '{"hostname":"%s","gpu":"fake","nics":[],"python":"/detected/%s/python"}\n' "$rank" "$rank"
""")
    ssh.chmod(0o700)
    conf = root / "fleet.conf"
    for count in (1, 2, 4):
        nodes = ",".join(str(i) for i in range(count))
        for option, expected in (([], "/detected/0/python"), (["--python", "/chosen/python"], "/chosen/python")):
            subprocess.run(["bash", launcher, "discover", "--nodes", nodes, "--out", conf, *option],
                           env=dict(PATH=f"{folder}:/usr/bin:/bin", TMPDIR=folder), check=True, timeout=5)
            settings = dict(line.split("=", 1) for line in conf.read_text().splitlines() if "=" in line)
            assert settings["WORLD_SIZE"] == str(count)
            assert settings["PYTHON_BIN"] == expected, settings
print("Discovery selected the expected Python on one, two and four ranks")
