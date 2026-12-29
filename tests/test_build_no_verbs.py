"""Build the host transports without libibverbs. Only CUDA headers are needed."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class BuildWithoutVerbs(unittest.TestCase):
    def test_host_transports(self):
        engines = Path(__file__).resolve().parents[1] / "engines"
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        with tempfile.TemporaryDirectory() as tmp:
            for engine, standard in (("ds41j", "c++20"), ("glm54", "c++17")):
                with self.subTest(engine=engine):
                    root = engines / engine
                    subprocess.run([
                        os.environ.get("CXX", "c++"), f"-std={standard}",
                        "-I", root / "include", "-I", cuda / "include",
                        "-c", root / f"src/comm/{engine}_comm.cpp",
                        "-o", Path(tmp) / f"{engine}.o",
                    ], check=True)


if __name__ == "__main__":
    unittest.main()
