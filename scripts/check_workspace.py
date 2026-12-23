"""Check workspace boundaries and direct Tokio dependencies, including optional, build and test dependencies."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"], cwd=root
))
business = {"event", "game", "vulkan_renderer"}
expected = {
    "baka_render_vvv": business | {"communication"},
    "communication": set(),
    **{name: {"communication"} for name in business},
}
packages = {p["name"]: p for p in metadata["packages"]}
if packages.keys() != expected.keys():
    raise SystemExit(f"Unexpected workspace members: {packages.keys() ^ expected.keys()}")
for name, package in packages.items():
    if name in {"communication", "event", "game"} and any(dep["name"] == "tokio" for dep in package["dependencies"]):
        raise SystemExit(f"{name} must not depend directly on Tokio")
    actual = {Path(dep["path"]).resolve() for dep in package["dependencies"] if "path" in dep}
    allowed = {Path(packages[dep]["manifest_path"]).parent.resolve() for dep in expected[name]}
    if actual != allowed:
        raise SystemExit(f"{name}: expected {allowed}, found {actual}")
