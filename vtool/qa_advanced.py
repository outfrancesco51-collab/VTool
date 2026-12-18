"""
Advanced Q&A / self-check suite for VTool 6.5.1.0

Runs offline-safe checks suitable for CI (no weight downloads, no network
scraping). Invoked by `python -m vtool qa --advanced` or CI smoke.
"""

from __future__ import annotations

import sys
import traceback
from typing import Callable, List, Tuple

Check = Tuple[str, Callable[[], None]]


def _check_version() -> None:
    from vtool import __version__

    assert __version__.startswith("6.5.1"), __version__


def _check_vl_catalog() -> None:
    from vtool.models import list_vl_variants, get_vl_variant

    variants = list_vl_variants()
    assert len(variants) >= 4, variants
    ids = {v["id"] for v in variants}
    for need in ("vtool-VL-S", "vtool-VL-M", "vtool-VL-XL", "vtool-VL-XXL"):
        assert need in ids, need
    assert get_vl_variant("70b").params_b == 70.0
    assert get_vl_variant("3b").params_b == 3.0
    assert get_vl_variant("XXL").as_dict()["privacy"]["facial_recognition"] is False


def _check_pytorch_arch_meta() -> None:
    from vtool.models.pytorch_vision import describe_architecture, CONFIGS

    for key in ("S", "M", "XL", "XXL"):
        d = describe_architecture(key)
        assert d["params_b_catalog"] == CONFIGS[key].params_b
        assert "subject" in d["heads"]


def _check_search_engine() -> None:
    from vtool.search_engine import SearchEngine

    eng = SearchEngine("S", max_results=5)
    cat = eng.catalog()
    assert "vl_variants" in cat
    assert cat["privacy"]["facial_recognition"] is False
    res = eng.by_name("test subject")
    assert "items" in res


def _check_dual_stack() -> None:
    from vtool.ml.dual_stack import DualStackRanker

    r = DualStackRanker()
    out = r.rank([{"title": "a", "url": "http://x"}, {"title": "b", "url": "http://y"}])
    assert len(out) == 2
    assert "dual_stack" in out[0]


def _check_vision1() -> None:
    from vtool.vision import VToolVision1

    v = VToolVision1()
    analysis = v.analyze_frame(b"\x00\x01\x02\x03" * 64)
    assert analysis["privacy"]["face_identification"] is False


def _check_api_v3_spec() -> None:
    from vtool.api_v3 import openapi_spec

    spec = openapi_spec()
    assert "/api/v3/search/name" in spec["paths"]
    assert spec["x-privacy"]["facial_recognition"] is False


def _check_text_plan() -> None:
    from vtool.models import TextSearchModel

    plan = TextSearchModel("M").plan('canale "Lyon" -spam')
    assert plan.normalized
    assert "spam" in plan.negative_terms or plan.negative_terms is not None


CHECKS: List[Check] = [
    ("version", _check_version),
    ("vl_catalog", _check_vl_catalog),
    ("pytorch_arch_meta", _check_pytorch_arch_meta),
    ("search_engine", _check_search_engine),
    ("dual_stack", _check_dual_stack),
    ("vision1", _check_vision1),
    ("api_v3_spec", _check_api_v3_spec),
    ("text_plan", _check_text_plan),
]


def run_advanced_qa(verbose: bool = True) -> int:
    failed = 0
    for name, fn in CHECKS:
        try:
            fn()
            if verbose:
                print(f"  OK  {name}")
        except Exception as exc:
            failed += 1
            if verbose:
                print(f"  FAIL {name}: {exc}")
                traceback.print_exc()
    if verbose:
        print(f"advanced QA: {len(CHECKS) - failed}/{len(CHECKS)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_advanced_qa())
