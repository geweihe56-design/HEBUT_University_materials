"""解析提交目录中的数据清单及其可移植的 UIUC 图像引用。"""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data" / "public"
REAL = ROOT / "data" / "real_data"
CONFIG = ROOT / "configs" / "config.json"
# The cache contains CarData/ and CarData.tar.gz, outside the submission.
CACHE = Path(os.environ.get("UIUC_CACHE") or ROOT.parent / "data").expanduser().resolve()


def image_path(reference):
    path = Path(reference)
    if path.parts[:2] == ("data", "CarData"):
        return CACHE.joinpath(*path.parts[1:])
    return ROOT / path


def public_reference(path):
    return (Path("data") / path.relative_to(CACHE)).as_posix()
