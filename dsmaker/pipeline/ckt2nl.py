"""
Input: circuit schematic image
Output: JSON list of netlists for all circuits in the image
Uses: Google Gemini gemini-3-pro-preview (image + text)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, List, Dict, Tuple, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from llm_model import GeminiModel


MODEL_NAME = "gemini-3-flash-preview"
TEST_IMAGE = (
    r"cktimg/Power Electronics Handbook, Rashid/page_0079_det001.png"
)


def build_prompt() -> str:
    return (
        """You get two images: (1) a circuit crop and (2) the full source PDF page.
Use the source page for labels/context; extract every circuit in the crop.
Topology only; no simulation commands. Use standard SPICE components; X for subcircuits.
First line of the netlist MUST BE title. Nodes numbered sequentially from 0, only numerical node names. If node names are given in the image, add the mapping in comments of the netlist.
Output a JSON list of objects with:
  "netlist" (string), "name" (list of possible circuit names), "desc" (brief description).
If no circuit is present, return null for all fields.
Ensure valid JSON.
Output MUST NOT include source page specific identifiers (figure numbers, book names, etc.). So, no figure names/numbers in the name.
If a component value is missing, use a sensible placeholder (e.g., 10k resistors, 10u capacitors, 1N4148 diodes, 2N2222 BJTs, TL081 opamps).
No need to include .model statements, they will be added later.
Include all components in the netlist, even implicit ones (e.g., voltage sources not shown but written as Vdd, Vin etc.).

VERY IMPORTANT: The netlist should only be for the circuit(s) present in the circuit crop image. The source page image is only for fetching description/labels, NOT for extracting additional circuits. ONLY look at the circuit crop image for the actual circuit topology.

Make netlist according to standard NGSPICE syntax. Ngspice element guide:
A:XSPICE B:Behavioral C:Cap D:Diode E:VCVS F:CCCS G:VCCS H:CCVS I:Current Source J:JFET K:MutualL L:Inductor M:MOSFET N:VerilogA O:LossyTL P:CPL Q:BJT R:R S:VSW T:TL U:RC/XSPICE V:V W:ISW X:Subckt Y:TXL Z:MESFET

When wires overlap, carefully check whether they are electrically connected or merely crossing. An overlap alone does not imply a connection; typically, a dot indicates a junction, while no dot means the wires simply pass over each other. Although there can be expection, so pay close attention.

"""
    )


def _source_page_from_circuit_img(img_path: str) -> Optional[str]:
    """
    Given a circuit crop path like:
      cktimg/<book_name>/page_0917_det005.png
    return the source page image path:
      temp/<book_name>/pdf2img/page_0917.png

    Also supports figure crops under:
      temp/<book_name>/img2fig/page_0917_det005.png
    """
    p = Path(img_path)
    # Expected: [..., "cktimg", book, filename]
    if "cktimg" in p.parts:
        try:
            idx = p.parts.index("cktimg")
            book = p.parts[idx + 1]
            page_stub = p.stem.split("_det")[0]  # page_0917
            return str(Path("temp") / book / "pdf2img" / f"{page_stub}.png")
        except Exception:
            pass
    # New pipeline: [..., "temp", book, "img2fig", filename]
    if "img2fig" in p.parts:
        try:
            idx = p.parts.index("img2fig")
            prefix = Path(*p.parts[:idx])  # e.g., temp/<book>
            page_stub = p.stem.split("_det")[0]
            return str(prefix / "pdf2img" / f"{page_stub}.png")
        except Exception:
            pass
    # Fallback: best-effort
    page_stub = p.stem.split("_det")[0]
    book = p.parent.parent.name if p.parent.parent != p.parent else p.parent.name
    return str(Path("temp") / book / "pdf2img" / f"{page_stub}.png")


def _usage_counts(meta: Any) -> Dict[str, Any]:
    """
    Extract token usage counts from the model response metadata (best-effort; fields may vary).
    """
    if meta is None:
        return {}
    # Some SDKs expose attributes; others dict-like. Support both.
    def get_val(key: str):
        if isinstance(meta, dict):
            return meta.get(key)
        return getattr(meta, key, None)

    fields = [
        "total_token_count",
        "prompt_token_count",
        "candidates_token_count",
        "input_token_count",
        "output_token_count",
        "input_tokens",
        "output_tokens",
    ]
    return {k: v for k in fields if (v := get_val(k)) is not None}


def image_to_netlists(image_path: str, return_usage: bool = False) -> List[Dict[str, Any]] | Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    source_page = _source_page_from_circuit_img(image_path)
    source_exists = bool(source_page and os.path.isfile(source_page))
    if not source_exists:
        raise FileNotFoundError(
            f"Source page image not found for {image_path}. Expected: {source_page}"
        )

    model = GeminiModel(
        model_name=MODEL_NAME,
        system_content=build_prompt(),
        return_json=True,
    )
    prompt = "Generate the circuit netlist(s) using the provided images."
    images_arg = [image_path, source_page]
    result = model.generate(
        prompt,
        image_path=images_arg,
        return_json=True,
        keep_history=False,
    )
    usage = _usage_counts(getattr(model, "last_usage_metadata", None))
    if return_usage:
        return result, usage
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate netlist(s) from a circuit crop + source page.")
    parser.add_argument("image", nargs="?", default=TEST_IMAGE, help="Path to circuit crop image (defaults to TEST_IMAGE).")
    args = parser.parse_args()

    netlists, usage = image_to_netlists(args.image, return_usage=True)
    print(json.dumps(netlists, indent=2))
    if usage:
        total = usage.get("total_token_count")
        prompt = usage.get("prompt_token_count") or usage.get("input_token_count") or usage.get("input_tokens")
        output = usage.get("candidates_token_count") or usage.get("output_token_count") or usage.get("output_tokens")
        print("\nToken usage:")
        if total is not None:
            print(f"  total:   {total}")
        if prompt is not None:
            print(f"  input:   {prompt}")
        if output is not None:
            print(f"  output:  {output}")
    else:
        print("\nToken usage: not available from response.")
