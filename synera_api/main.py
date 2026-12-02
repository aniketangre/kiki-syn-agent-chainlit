"""
synera_api/main.py
------------------
FastAPI wrapper around syneraheadless.exe.

Exposes two endpoints that the LangGraph agent tools call via HTTP instead
of running the executable directly. This decouples the agent (which can run
anywhere, including cloud) from the Windows machine where Synera is installed.

Endpoints:
    GET  /health                  — liveness check
    POST /reconstruct_lattice     — runs reconstruct_lattice.syn
    POST /create_pattern          — runs create_pattern.syn

Start:
    uvicorn synera_api.main:app --port 8001 --reload

Environment (.env in the project root):
    SYNERA_EXE   — path to syneraheadless.exe (default: syneraheadless.exe)
"""

import base64
import copy
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

SYNERA_EXE = os.environ.get("SYNERA_EXE", "syneraheadless.exe")
TOOLS_DIR  = Path(__file__).parent    # workflows live inside synera_api/

app = FastAPI(
    title="Synera API",
    description="HTTP wrapper around syneraheadless.exe for reconstruct_lattice and create_pattern workflows.",
    version="1.0.0",
    debug=True,
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

CELL_TYPES = [
    "GYR", "SCH", "DTPMS", "SPP", "SC",
    "BCC", "FCC", "DIA",  "FLU", "OCT",
    "KEV", "DDK2", "HCG", "PSM2", "RDO", "TEG3",
]


class LatticeRequest(BaseModel):
    cell_type:  str   = Field(..., description="Lattice cell type tag, e.g. GYR, BCC, FCC")
    vol_frac:   float = Field(0.25, ge=0.0, le=1.0,   description="Volume fraction (0–1)")
    x_rotation: float = Field(0.0,  ge=-360, le=360,  description="Rotation around X axis in degrees")
    y_rotation: float = Field(0.0,  ge=-360, le=360,  description="Rotation around Y axis in degrees")
    z_rotation: float = Field(0.0,  ge=-360, le=360,  description="Rotation around Z axis in degrees")


class PatternRequest(BaseModel):
    pattern_type: int   = Field(1,   ge=0, le=2,   description="0=Curved Beam, 1=Glass Sponge 1, 2=Glass Sponge 2")
    u_spacing:    float = Field(0.5, gt=0,          description="Spacing in U direction")
    v_spacing:    float = Field(0.5, gt=0,          description="Spacing in V direction")
    u_size:       float = Field(1.0, gt=0,          description="Pattern size in U direction")
    v_size:       float = Field(1.0, gt=0,          description="Pattern size in V direction")


class SyneraResponse(BaseModel):
    success:       bool
    solution_time: Optional[str]  = None
    outputs:       dict           = {}
    errors:        list           = []
    exports:       dict           = {}
    image_b64:     Optional[str]  = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fill_template(template: list, values: dict) -> list:
    """Replace named inputs in a Synera JSON input template."""
    filled = copy.deepcopy(template)
    for inp in filled:
        name = inp.get("name")
        if name in values:
            inp["value"] = {"stringValue": {"0": [str(values[name])]}}
    return filled


def _run_synera(
    syn_file: str,
    filled_template: list,
    output_file: str,
    results_dir: str,
    export_formats: tuple = (".png",),
) -> None:
    """Write a temp input file and invoke syneraheadless.exe."""
    os.makedirs(results_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(filled_template, tmp, indent=2)
        input_path = tmp.name

    subprocess.run(
        [
            SYNERA_EXE, "execute",
            "--file",            syn_file,
            "--jsoninput",       input_path,
            "--output",          output_file,
            "--exportformat",    *export_formats,
            "--exportdirectory", results_dir,
        ],
        capture_output=True,
        text=True,
    )


def _parse_output(output_file: str) -> dict:
    """Read and clean the JSON that Synera writes after execution."""
    p = Path(output_file)
    if not p.exists():
        return {"success": False, "errors": ["Synera produced no output file."]}

    raw = json.loads(p.read_text(encoding="utf-8"))

    outputs = {}
    for o in raw.get("outputs", []):
        vals = o.get("value", {}).get("stringValue", {}).get("0", [])
        outputs[o["name"]] = vals[0] if len(vals) == 1 else vals

    return {
        "success":       raw.get("success", False),
        "solution_time": raw.get("solutionTime"),
        "outputs":       outputs,
        "errors":        raw.get("errors", []) + raw.get("nodeErrors", []),
    }


def _encode_image(path: Path) -> Optional[str]:
    """Return a file as a base64 string, or None if the file does not exist."""
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["status"])
def health():
    """Liveness check — also verifies syneraheadless.exe is reachable."""
    exe_found = Path(SYNERA_EXE).exists() or _on_path(SYNERA_EXE)
    return {
        "status":    "ok" if exe_found else "degraded",
        "synera_exe": SYNERA_EXE,
        "exe_found":  exe_found,
    }


@app.post("/reconstruct_lattice", response_model=SyneraResponse, tags=["tools"])
def reconstruct_lattice(req: LatticeRequest):
    """
    Run the reconstruct_lattice Synera workflow.

    Validates the cell_type, fills the input template, executes the .syn file,
    and returns the result with the lattice_image.png encoded as base64.
    """
    cell = req.cell_type.strip().upper()
    if cell not in CELL_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown cell_type '{req.cell_type}'. Valid: {', '.join(CELL_TYPES)}",
        )

    tool_dir    = TOOLS_DIR / "reconstruct_lattice"
    results_dir = str(tool_dir / "Results")
    output_file = str(tool_dir / "reconstruct_lattice_output.json")

    template = json.loads((tool_dir / "reconstruct_lattice_input.json").read_text(encoding="utf-8"))
    filled   = _fill_template(template, {
        "cell_type":  cell,
        "vol_frac":   req.vol_frac,
        "x_rotation": req.x_rotation,
        "y_rotation": req.y_rotation,
        "z_rotation": req.z_rotation,
    })

    _run_synera(str(tool_dir / "reconstruct_lattice.syn"), filled, output_file, results_dir)

    result = _parse_output(output_file)
    result["exports"]   = {"lattice_image": str(Path(results_dir) / "lattice_image.png")}
    result["image_b64"] = _encode_image(Path(results_dir) / "lattice_image.png")
    return result


@app.post("/create_pattern", response_model=SyneraResponse, tags=["tools"])
def create_pattern(req: PatternRequest):
    """
    Run the create_pattern Synera workflow.

    Fills the input template, executes the .syn file, and returns the result
    with pattern_image.png encoded as base64.
    """
    tool_dir    = TOOLS_DIR / "create_pattern"
    results_dir = str(tool_dir / "Results")
    output_file = str(tool_dir / "create_pattern_output.json")

    template = json.loads((tool_dir / "create_pattern_input.json").read_text(encoding="utf-8"))
    filled   = _fill_template(template, {
        "pattern-type": req.pattern_type,
        "u-spacing":    req.u_spacing,
        "v-spacing":    req.v_spacing,
        "u-size":       req.u_size,
        "v-size":       req.v_size,
    })

    _run_synera(
        str(tool_dir / "create_pattern.syn"),
        filled,
        output_file,
        results_dir,
        export_formats=(".step", ".png"),
    )

    result = _parse_output(output_file)
    result["exports"] = {
        "geometry":      str(Path(results_dir) / "geometry.step"),
        "pattern_image": str(Path(results_dir) / "pattern_image.png"),
    }
    result["image_b64"] = _encode_image(Path(results_dir) / "pattern_image.png")
    return result


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _on_path(exe: str) -> bool:
    """Check if an executable name resolves on the system PATH."""
    import shutil
    return shutil.which(exe) is not None
