
import os
import re
from typing import Optional, List, Dict, Any
import math
import fractions
import logging

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn

# --------- Logging ---------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("smartquote_parser")

# --------- Configuration ---------
CATALOG_PATH = os.environ.get("SMARTQUOTE_CATALOG", "product.xlsx")
THICKNESS_FALLBACK_MAX_DIFF = 0.125  # inches tolerance for fallback

# --------- Normalization Helpers ---------
def normalize_grade(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    raw = raw.strip().upper()
    variants = []
    if "/" in raw:
        parts = [p.strip() for p in raw.split("/") if p.strip()]
        # ensure base numeric part comes first if it exists (e.g., "317/317L" -> ["317","317L","317/317L"])
        variants.extend(parts)
        variants.append(raw.replace(" ", ""))  # the combined form last
    else:
        variants.append(raw)
    # dedupe preserving order
    seen = set()
    deduped = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            deduped.append(v)
    return deduped

def normalize_shape(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    r = raw.strip().upper()
    if "ROUND" in r:
        return "ROUND_BAR"
    if "BAR" in r:
        return "RECTANGULAR_BAR"
    if "PLATE" in r or "SHEET" in r or "FLAT" in r:
        return "PLATE"
    if "PIPE" in r:
        return "PIPE"
    if "TUBING" in r or "TUBE" in r:
        return "TUBING"
    return r  # fallback ambiguous

def thickness_to_code(thk: float) -> str:
    val = int(round(thk * 1000))
    return f"{val:04d}"

def diameter_to_code(diameter: float) -> str:
    val = int(round(diameter * 1000))
    return f"{val:04d}"


def extract_thickness_from_text(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    # Look for fractional like 3/8"
    frac = re.search(r'(\d+/\d+)"', text)
    if frac:
        try:
            return float(fractions.Fraction(frac.group(1)))
        except:
            pass
    # Decimal inches like 0.375" or values followed by inch or "
    dec = re.search(r'(\d+(\.\d+)?)(?=\s*(?:\"|inch))', text, re.IGNORECASE)
    if dec:
        try:
            return float(dec.group(1))
        except:
            pass
    return None

# --------- Catalog Loader ---------
class ProductCatalog:
    def __init__(self, excel_path: str):
        self.df: pd.DataFrame = pd.read_excel(excel_path, dtype=str)
        # normalize key columns
        self.df["Internal Reference"] = self.df["Internal Reference"].str.strip().astype(str)
        self.df["Variant Type"] = self.df.get("Variant Type", "").fillna("").astype(str).str.strip().str.lower()
        self.df["Product Desc"] = self.df.get("Product Desc", "").fillna("").astype(str)
        logger.info("Catalog loaded with %d rows from %s", len(self.df), excel_path)

    def find_plate_exact(self, grade_variant: str, thickness: float):
        code = thickness_to_code(thickness)
        candidate_ir = f"{grade_variant}{code}"
        subset = self.df[
            (self.df["Internal Reference"].str.upper() == candidate_ir.upper())
            & (self.df["Variant Type"] == "flat")
        ]
        if not subset.empty:
            return subset.iloc[0]
        return None

    def find_plate_gauge(self, grade_variant: str, gauge: Any):
        candidate_ir = f"{grade_variant}{int(gauge)}GA"
        subset = self.df[
            (self.df["Internal Reference"].str.upper() == candidate_ir.upper())
            & (self.df["Variant Type"] == "flat")
        ]
        if not subset.empty:
            return subset.iloc[0]
        return None

    def plate_thickness_fallbacks(self, grade_variant: str, target_thickness: float):
        candidates = []
        prefix = grade_variant.upper()
        for _, row in self.df[self.df["Variant Type"] == "flat"].iterrows():
            ir = row["Internal Reference"].upper()
            if not ir.startswith(prefix):
                continue
            suffix = ir[len(prefix):]
            m = re.match(r"(\d{4})", suffix)
            if m:
                try:
                    thickness_val = int(m.group(1)) / 1000.0
                    diff = abs(thickness_val - target_thickness)
                    if diff <= THICKNESS_FALLBACK_MAX_DIFF:
                        candidates.append((diff, row, thickness_val))
                except:
                    continue
        candidates.sort(key=lambda x: x[0])
        return candidates

    def find_round_bar(self, candidate_ir: str):
        subset = self.df[
            (self.df["Internal Reference"].str.upper() == candidate_ir.upper())
            & (self.df["Variant Type"] == "long")
        ]
        if not subset.empty:
            return subset.iloc[0]
        return None

    def search_round_bar_fuzzy(self, diameter: float):
        looking = f"{diameter:.4f}".rstrip("0").rstrip(".")
        for _, row in self.df[self.df["Product Desc"].str.contains("ROUND BAR", case=False, na=False)].iterrows():
            desc = row["Product Desc"]
            if looking in desc:
                return row
        return None

# --------- Matching Logic ---------
def match_plate(product: Dict[str, Any], catalog: ProductCatalog):
    grade_variants = normalize_grade(product.get("grade"))
    thickness = product.get("thickness")
    gauge = product.get("gauge")
    dims = product.get("dimensions") or {}
    resp = {
        "internal_ref": None,
        "match_pass": "none",
        "score": 0.0,
        "alternatives": [],
        "notes": None,
        "clarification_prompt": None,
        "form": None,
        "cost": None,
        "unit_of_measure": None
    }

    # ring detection
    if dims.get("outer_diameter") is not None and dims.get("inner_diameter") is not None:
        resp["form"] = "ring"

    # exact thickness match
    if thickness is not None:
        for gv in grade_variants:
            row = catalog.find_plate_exact(gv, thickness)
            if row is not None:
                resp["internal_ref"] = row["Internal Reference"]
                resp["match_pass"] = "exact"
                resp["score"] = 1.0
                # Extract cost and unit of measure
                try:
                    resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
                except (ValueError, TypeError):
                    resp["cost"] = None
                resp["unit_of_measure"] = row.get("Unit of Measure")
                return resp
        # fallback nearest thickness
        for gv in grade_variants:
            fallbacks = catalog.plate_thickness_fallbacks(gv, thickness)
            if fallbacks:
                diff, row, used_thickness = fallbacks[0]
                resp["internal_ref"] = row["Internal Reference"]
                resp["match_pass"] = "partial"
                resp["score"] = max(0.0, 1.0 - diff / THICKNESS_FALLBACK_MAX_DIFF) * 0.8
                resp["notes"] = f"Closest thickness fallback used: {used_thickness}\" for requested {thickness}\"."
                # Extract cost and unit of measure
                try:
                    resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
                except (ValueError, TypeError):
                    resp["cost"] = None
                resp["unit_of_measure"] = row.get("Unit of Measure")
                resp["alternatives"] = [{
                    "internal_ref": row["Internal Reference"],
                    "reason": f"fallback thickness {used_thickness}\" (diff {diff:.3f})",
                    "score": resp["score"]
                }]
                return resp
        resp["notes"] = f"No plate of grade {grade_variants} with thickness {thickness}\" found."
        return resp

    # gauge-based plate
    if gauge is not None:
        for gv in grade_variants:
            row = catalog.find_plate_gauge(gv, gauge)
            if row is not None:
                resp["internal_ref"] = row["Internal Reference"]
                resp["match_pass"] = "exact"
                resp["score"] = 1.0
                # Extract cost and unit of measure
                try:
                    resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
                except (ValueError, TypeError):
                    resp["cost"] = None
                resp["unit_of_measure"] = row.get("Unit of Measure")
                return resp
        resp["notes"] = f"Gauge-based plate for grade {grade_variants} gauge {gauge} not found."
        return resp

    resp["notes"] = "No thickness or gauge provided for plate; cannot resolve exact internal_ref."
    resp["clarification_prompt"] = "Please provide thickness or gauge for the plate (e.g., 0.375\" or 11 GA)."
    return resp

def match_rectangular_bar(product: Dict[str, Any], catalog: ProductCatalog):
    grade_variants = normalize_grade(product.get("grade"))
    thickness = product.get("thickness")
    width = product.get("dimensions", {}).get("width")
    resp = {
        "internal_ref": None,
        "match_pass": "none",
        "score": 0.0,
        "alternatives": [],
        "notes": None,
        "clarification_prompt": None,
        "candidates_tried": [],
        "cost": None,
        "unit_of_measure": None
    }

    if thickness is None or width is None:
        resp["notes"] = "Rectangular bar missing one of its cross-section dimensions."
        resp["clarification_prompt"] = "Please provide both dimensions, e.g., thickness and width (1.75 x 2.5)."
        return resp

    th_code = thickness_to_code(thickness)
    wd_code = thickness_to_code(width)

    # try rectangular bar internal_ref pattern
    for gv in grade_variants:
        clean = gv.replace("/", "").replace(" ", "")
        candidate_ir = f"F{clean}{th_code}X{wd_code}"
        resp["candidates_tried"].append(candidate_ir.upper())
        subset = catalog.df[
            (catalog.df["Internal Reference"].str.upper() == candidate_ir.upper())
            & (catalog.df["Variant Type"] == "long")
        ]
        if not subset.empty:
            row = subset.iloc[0]
            resp["internal_ref"] = row["Internal Reference"]
            resp["match_pass"] = "exact"
            resp["score"] = 1.0
            # Extract cost and unit of measure
            try:
                resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
            except (ValueError, TypeError):
                resp["cost"] = None
            resp["unit_of_measure"] = row.get("Unit of Measure")
            return resp

    # fallback to plate thickness (e.g., 3161750)
    for gv in grade_variants:
        plate_candidate_ir = f"{gv}{th_code}"
        resp["candidates_tried"].append(plate_candidate_ir.upper())
        subset = catalog.df[
            (catalog.df["Internal Reference"].str.upper() == plate_candidate_ir.upper())
            & (catalog.df["Variant Type"] == "flat")
        ]
        if not subset.empty:
            row = subset.iloc[0]
            resp["internal_ref"] = row["Internal Reference"]
            resp["match_pass"] = "partial"
            resp["score"] = 0.7
            resp["notes"] = f"Rectangular bar fell back to plate thickness match ({row['Internal Reference']})."
            # Extract cost and unit of measure
            try:
                resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
            except (ValueError, TypeError):
                resp["cost"] = None
            resp["unit_of_measure"] = row.get("Unit of Measure")
            return resp

    # generic long bar fallback of grade
    for gv in grade_variants:
        subset = catalog.df[
            (catalog.df["Product Desc"].str.contains(gv, case=False, na=False))
            & (catalog.df["Variant Type"] == "long")
        ]
        if not subset.empty:
            row = subset.iloc[0]
            resp["internal_ref"] = row["Internal Reference"]
            resp["match_pass"] = "partial"
            resp["score"] = 0.2
            resp["notes"] = f"Fallback to generic long bar of grade {gv}; exact rectangular {thickness}x{width} not found."
            return resp

    resp["notes"] = f"No rectangular bar match found for grade {product.get('grade')} size {thickness} x {width}."
    return resp

def match_round_bar(product: Dict[str, Any], catalog: ProductCatalog):
    grade_raw = product.get("grade", "")
    dims = product.get("dimensions", {}) or {}
    # support both diameter and outer_diameter keys
    diameter = None
    if dims.get("outer_diameter") is not None:
        try:
            diameter = float(dims.get("outer_diameter"))
        except:
            diameter = None
    elif dims.get("diameter") is not None:
        try:
            diameter = float(dims.get("diameter"))
        except:
            diameter = None

    resp = {
        "internal_ref": None,
        "match_pass": "none",
        "score": 0.0,
        "alternatives": [],
        "notes": None,
        "candidates_tried": [],
        "cost": None,
        "unit_of_measure": None
    }

    if diameter is None:
        resp["notes"] = "No diameter provided for round bar."
        return resp

    code = diameter_to_code(diameter)
    grade_variants = normalize_grade(grade_raw)
    candidates = []
    for gv in grade_variants:
        clean = gv.replace(" ", "")
        candidates.append(f"R{clean}{code}")
        candidates.append(f"R{clean}PSQ{code}")
    if "/" in grade_raw:
        first = grade_raw.split("/")[0].strip()
        candidates.append(f"R{first}{code}")
        candidates.append(f"R{first}PSQ{code}")

    # dedupe preserving order
    seen = set()
    ordered = []
    for c in candidates:
        cu = c.upper()
        if cu not in seen:
            seen.add(cu)
            ordered.append(cu)

    for cand in ordered:
        resp["candidates_tried"].append(cand)
        row = catalog.find_round_bar(cand)
        if row is not None:
            resp["internal_ref"] = row["Internal Reference"]
            resp["match_pass"] = "exact"
            resp["score"] = 1.0
            # Extract cost and unit of measure
            try:
                resp["cost"] = float(row.get("Cost", 0)) if row.get("Cost") else None
            except (ValueError, TypeError):
                resp["cost"] = None
            resp["unit_of_measure"] = row.get("Unit of Measure")
            return resp

    # fuzzy fallback
    fuzzy = catalog.search_round_bar_fuzzy(diameter)
    if fuzzy is not None:
        resp["internal_ref"] = fuzzy["Internal Reference"]
        resp["match_pass"] = "partial"
        resp["score"] = 0.5
        resp["notes"] = f"Fuzzy fallback on ROUND BAR description containing diameter {diameter}."
        # Extract cost and unit of measure
        try:
            resp["cost"] = float(fuzzy.get("Cost", 0)) if fuzzy.get("Cost") else None
        except (ValueError, TypeError):
            resp["cost"] = None
        resp["unit_of_measure"] = fuzzy.get("Unit of Measure")
        return resp

    resp["notes"] = f"No round bar match found for grade '{grade_raw}' diameter {diameter}."
    return resp

def match_pipe(product: Dict[str, Any], catalog: ProductCatalog):
    resp = {
        "internal_ref": None,
        "match_pass": "none",
        "score": 0.0,
        "alternatives": [],
        "notes": f"Pipe with notes '{product.get('notes')}' not in system.",
        "clarification_prompt": None,
        "cost": None,
        "unit_of_measure": None
    }
    return resp

def match_tubing(product: Dict[str, Any], catalog: ProductCatalog):
    grade_raw = product.get("grade", "")
    dims = product.get("dimensions", {}) or {}
    outer = dims.get("outer_diameter")
    inner = dims.get("inner_diameter")
    grade_variants = normalize_grade(grade_raw)

    resp = {
        "internal_ref": None,
        "match_pass": "none",
        "score": 0.0,
        "alternatives": [],
        "notes": None,
        "clarification_prompt": None,
        "form": "hollow_tube",
        "candidates_tried": [],
        "cost": None,
        "unit_of_measure": None
    }

    if outer is None or inner is None:
        resp["notes"] = "Incomplete tubing dimensions; need both outer and inner diameter."
        resp["clarification_prompt"] = "Please provide both outer and inner diameters for the tubing."
        return resp

    try:
        outer_f = float(outer)
        inner_f = float(inner)
        wall = (outer_f - inner_f) / 2.0
    except:
        resp["notes"] = "Invalid numeric values for tubing diameters."
        return resp

    # fallback: suggest solid round bar of outer diameter
    diameter = outer_f
    diameter_code = diameter_to_code(diameter)
    for gv in grade_variants:
        clean = gv.replace("/", "").replace(" ", "")
        candidate_ir = f"R{clean}{diameter_code}"
        resp["candidates_tried"].append(candidate_ir.upper())
        subset = catalog.df[
            (catalog.df["Internal Reference"].str.upper() == candidate_ir.upper())
            & (catalog.df["Variant Type"] == "long")
        ]
        if not subset.empty:
            row = subset.iloc[0]
            resp["alternatives"].append({
                "internal_ref": row["Internal Reference"],
                "reason": "Fallback to solid round bar since hollow tubing SKU missing.",
                "score": 0.2
            })
            resp["notes"] = (
                f"No hollow tubing SKU found for grade '{grade_raw}' with outer {outer} and inner {inner}. "
                f"Suggested fallback: solid round bar {row['Internal Reference']}."
            )
            resp["clarification_prompt"] = (
                "Do you want to proceed with the solid round bar fallback, treat this as a custom hollow tube (fabrication), "
                "or add a new tubing SKU to the catalog?"
            )
            return resp

    resp["notes"] = (
        f"No tubing or fallback solid bar found for grade '{grade_raw}' with outer {outer} and inner {inner}."
    )
    resp["clarification_prompt"] = (
        "No matching tubing or solid round bar exists. Would you like to define a new tubing SKU or revise the request?"
    )
    return resp

def route_product(product: Dict[str, Any], catalog: ProductCatalog):
    inferred = {}
    # Infer thickness from notes if missing
    if product.get("thickness") is None:
        inferred_thk = extract_thickness_from_text(product.get("notes", "") or "")
        if inferred_thk is not None:
            product["thickness"] = inferred_thk
            inferred["thickness_inferred"] = True

    shape_raw = product.get("shape")
    shape = normalize_shape(shape_raw)

    # If shape is missing, infer plausible default
    if not shape:
        dims = product.get("dimensions") or {}
        if product.get("gauge") is not None or (dims.get("width") and dims.get("length")):
            shape = "PLATE"
            inferred["shape_inferred"] = True
        elif dims.get("outer_diameter") and dims.get("inner_diameter"):
            shape = "TUBING"
            inferred["shape_inferred"] = True
        elif dims.get("outer_diameter") or dims.get("diameter"):
            shape = "ROUND_BAR"
            inferred["shape_inferred"] = True

    if shape == "PLATE":
        res = match_plate(product, catalog)
    elif shape == "RECTANGULAR_BAR":
        res = match_rectangular_bar(product, catalog)
    elif shape == "ROUND_BAR":
        res = match_round_bar(product, catalog)
    elif shape == "PIPE":
        res = match_pipe(product, catalog)
    elif shape == "TUBING":
        res = match_tubing(product, catalog)
    else:
        if not shape and product.get("thickness") is not None:
            res = match_plate(product, catalog)
        else:
            res = {
                "internal_ref": None,
                "match_pass": "none",
                "score": 0.0,
                "alternatives": [],
                "notes": f"Unhandled or ambiguous shape '{shape_raw}'",
                "clarification_prompt": "Please specify the shape more clearly (e.g., PLATE, ROUND BAR, RECTANGULAR BAR, TUBING)."
            }

    # Annotate inference in notes/clarification if applicable
    if inferred.get("shape_inferred"):
        prefix = "Inferred shape as " + (shape.replace("_", " ").title() if shape else "Unknown")
        existing_notes = res.get("notes") or ""
        res["notes"] = f"{prefix}. {existing_notes}".strip()
        if not res.get("clarification_prompt"):
            res["clarification_prompt"] = "Shape was inferred; please confirm if this is correct."
    if inferred.get("thickness_inferred"):
        prefix = f"Inferred thickness {product.get('thickness')}\" from notes"
        existing_notes = res.get("notes") or ""
        res["notes"] = f"{prefix}. {existing_notes}".strip()
        if not res.get("clarification_prompt"):
            res["clarification_prompt"] = "Thickness was inferred from notes; please confirm if correct."
    return res

# --------- Schemas ---------
class Dimensions(BaseModel):
    width: Optional[float] = None
    length: Optional[float] = None
    outer_diameter: Optional[float] = None
    inner_diameter: Optional[float] = None
    diameter: Optional[float] = None

class ProductRequest(BaseModel):
    grade: Optional[str]
    shape: Optional[str]
    thickness: Optional[float]
    quantity: Optional[int]
    dimensions: Optional[Dimensions]
    gauge: Optional[float]
    notes: Optional[str]
    needs_clarification: Optional[bool] = False
    clarification_prompt: Optional[str] = None

class Alternative(BaseModel):
    internal_ref: str
    reason: str
    score: float

class ProductResponse(BaseModel):
    grade: Optional[str]
    shape: Optional[str]
    internal_ref: Optional[str]
    match_pass: str
    score: float
    alternatives: List[Alternative] = Field(default_factory=list)
    notes: Optional[str]
    clarification_prompt: Optional[str] = None
    form: Optional[str] = None
    cost: Optional[float] = None
    unit_of_measure: Optional[str] = None

# --------- FastAPI app ---------
app = FastAPI(title="SmartQuote Integrated Product Matcher")
catalog = ProductCatalog(CATALOG_PATH)

@app.post("/match-products", response_model=List[ProductResponse])
def match_products(requests: List[ProductRequest]):
    out: List[ProductResponse] = []
    for req in requests:
        prod_dict = req.dict()
        prod_dict["dimensions"] = prod_dict.get("dimensions") or {}
        result = route_product(prod_dict, catalog)
        alternatives = []
        for alt in result.get("alternatives", []):
            alternatives.append(Alternative(
                internal_ref=alt.get("internal_ref"),
                reason=alt.get("reason", ""),
                score=alt.get("score", 0.0)
            ))
        clar_prompt = result.get("clarification_prompt")
        if getattr(req, "needs_clarification", False) and getattr(req, "clarification_prompt", None):
            clar_prompt = req.clarification_prompt
        response = ProductResponse(
            grade=req.grade,
            shape=req.shape,
            internal_ref=result.get("internal_ref"),
            match_pass=result.get("match_pass", "none"),
            score=round(result.get("score", 0.0), 3),
            alternatives=alternatives,
            notes=result.get("notes"),
            clarification_prompt=clar_prompt,
            form=result.get("form"),
            cost=result.get("cost"),
            unit_of_measure=result.get("unit_of_measure")
        )
        out.append(response)
    return out

if __name__ == "__main__":
    uvicorn.run("service:app", host="0.0.0.0", port=8000, reload=True)
