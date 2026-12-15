"""Landscape design tools served over MCP Streamable HTTP at /mcp."""
from __future__ import annotations

import argparse
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import ezdxf
from astral import Observer
from astral.sun import azimuth, elevation, noon, sunrise, sunset
from ezdxf import units
from ezdxf.enums import TextEntityAlignment
from fastmcp import FastMCP
from pydantic import BaseModel, Field
from pymeeus.Epoch import Epoch
from pymeeus.Sun import Sun
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse

mcp = FastMCP("Landscape Design")
PLAN_DIR = Path(os.environ.get(
    "LANDSCAPE_DXF_DIR", Path(__file__).resolve().parent / "work" / "dxf"
)).resolve()
MWELO_SOURCE = "https://www.law.cornell.edu/regulations/california/23-CCR-493.3"
MWELO_WORKSHEET = "https://www.law.cornell.edu/regulations/california/23-CCR-2-Chapter-2-7-app-A"

Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Coordinate = Annotated[float, Field(allow_inf_nan=False)]
Label = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[^\x00-\x1f\x7f]+$")]
SunExposure = Literal["full_sun", "part_shade", "full_shade"]
WaterNeed = Literal["low", "moderate", "high"]
Point = tuple[Coordinate, Coordinate]


class Plant(BaseModel):
    common_name: str
    botanical_name: str
    zone_min: int
    zone_max: int
    sun: tuple[SunExposure, ...]
    water: WaterNeed
    mature_height_ft: tuple[float, float]
    pet_safe: bool


# Approximate mature heights and established water needs. Pet ratings refer
# to the listed species for cats and dogs. A cultivar may grow to a different size.
PLANTS = (
    Plant(common_name="Purple coneflower", botanical_name="Echinacea purpurea",
          zone_min=3, zone_max=8, sun=("full_sun", "part_shade"),
          water="low", mature_height_ft=(2, 5), pet_safe=True),
    Plant(common_name="Creeping thyme", botanical_name="Thymus serpyllum",
          zone_min=4, zone_max=8, sun=("full_sun",),
          water="low", mature_height_ft=(0.1, 0.33), pet_safe=True),
    Plant(common_name="Boston fern", botanical_name="Nephrolepis exaltata",
          zone_min=9, zone_max=11, sun=("part_shade", "full_shade"),
          water="high", mature_height_ft=(2, 3), pet_safe=True),
    Plant(common_name="Japanese painted fern", botanical_name="Athyrium niponicum",
          zone_min=4, zone_max=9, sun=("part_shade", "full_shade"),
          water="moderate", mature_height_ft=(1, 2), pet_safe=True),
    Plant(common_name="African violet", botanical_name="Streptocarpus ionanthus",
          zone_min=11, zone_max=12, sun=("part_shade",),
          water="moderate", mature_height_ft=(0.25, 0.75), pet_safe=True),
    Plant(common_name="Rosemary", botanical_name="Salvia rosmarinus",
          zone_min=8, zone_max=10, sun=("full_sun",),
          water="low", mature_height_ft=(2, 6), pet_safe=True),
    Plant(common_name="Common sunflower", botanical_name="Helianthus annuus",
          zone_min=2, zone_max=11, sun=("full_sun",),
          water="moderate", mature_height_ft=(3, 10), pet_safe=True),
    Plant(common_name="Camellia", botanical_name="Camellia japonica",
          zone_min=7, zone_max=9, sun=("part_shade",),
          water="moderate", mature_height_ft=(6, 12), pet_safe=True),
    Plant(common_name="English lavender", botanical_name="Lavandula angustifolia",
          zone_min=5, zone_max=8, sun=("full_sun",),
          water="low", mature_height_ft=(1.5, 3), pet_safe=False),
    Plant(common_name="English ivy", botanical_name="Hedera helix",
          zone_min=4, zone_max=9, sun=("part_shade", "full_shade"),
          water="moderate", mature_height_ft=(0.5, 1), pet_safe=False),
    Plant(common_name="Oleander", botanical_name="Nerium oleander",
          zone_min=8, zone_max=10, sun=("full_sun", "part_shade"),
          water="low", mature_height_ft=(6, 12), pet_safe=False),
    Plant(common_name="Lily of the valley", botanical_name="Convallaria majalis",
          zone_min=3, zone_max=8, sun=("part_shade", "full_shade"),
          water="moderate", mature_height_ft=(0.5, 1), pet_safe=False),
)


@mcp.tool
def search_plants(
    usda_zone: int | str | None = None,
    sun: SunExposure | None = None,
    water: WaterNeed | None = None,
    min_height_ft: Nonnegative | None = None,
    max_height_ft: Nonnegative | None = None,
    pet_safe: bool | None = None,
) -> dict:
    """Filter an embedded plant catalog. All supplied filters must match.

    USDA subzones such as 8b are matched at whole-zone resolution. Minimum
    and maximum heights bound the full mature height range. Pet safety
    refers to cats and dogs. Annuals list outdoor growing zones.
    """
    zone = None
    if usda_zone is not None:
        match = re.fullmatch(r"(1[0-3]|[1-9])[ab]?", str(usda_zone).strip().lower())
        if match is None:
            raise ValueError("USDA zone must be 1 through 13, optionally followed by a or b.")
        zone = int(match[1])
    if min_height_ft is not None and max_height_ft is not None and min_height_ft > max_height_ft:
        raise ValueError("Minimum height must be less than or equal to maximum height.")

    matches = [
        plant.model_dump(mode="json")
        for plant in PLANTS
        if (zone is None or plant.zone_min <= zone <= plant.zone_max)
        and (sun is None or sun in plant.sun)
        and (water is None or water == plant.water)
        and (min_height_ft is None or plant.mature_height_ft[0] >= min_height_ft)
        and (max_height_ft is None or plant.mature_height_ft[1] <= max_height_ft)
        and (pet_safe is None or pet_safe == plant.pet_safe)
    ]
    return {"count": len(matches), "plants": matches}


@mcp.tool
def estimate_materials(
    area_sq_ft: Positive,
    depth_in: Positive | None = None,
    waste_factor: Nonnegative = 0.10,
    cost_per_cubic_yard: Nonnegative | None = None,
    cost_per_sq_ft: Nonnegative | None = None,
) -> dict:
    """Estimate material quantities and costs.

    Pass waste as a fraction, for example 0.10 for 10%. Volume needs depth
    in inches. Supply either or both unit prices to price the adjusted
    quantities. The total adds the supplied cost components.
    """
    if cost_per_cubic_yard is not None and depth_in is None:
        raise ValueError("Depth is required when pricing by cubic yard.")
    adjusted_area = area_sq_ft * (1 + waste_factor)
    volume = adjusted_area * depth_in / 324 if depth_in is not None else None
    area_cost = round(adjusted_area * cost_per_sq_ft, 2) if cost_per_sq_ft is not None else None
    volume_cost = round(volume * cost_per_cubic_yard, 2) if cost_per_cubic_yard is not None else None
    costs = [cost for cost in (area_cost, volume_cost) if cost is not None]
    return {
        "area_sq_ft": area_sq_ft,
        "depth_in": depth_in,
        "waste_factor": waste_factor,
        "area_with_waste_sq_ft": round(adjusted_area, 4),
        "volume_with_waste_cubic_yards": round(volume, 4) if volume is not None else None,
        "area_cost": area_cost,
        "volume_cost": volume_cost,
        "total_cost": round(sum(costs), 2) if costs else None,
    }


def solar_events(observer: Observer, day: date, tz: ZoneInfo) -> dict:
    solar_noon = noon(observer, date=day, tzinfo=tz)
    result = {
        "local_date": day.isoformat(),
        "solar_noon": solar_noon.isoformat(),
        "noon_elevation_deg": round(elevation(observer, solar_noon), 3),
        "noon_azimuth_deg": round(azimuth(observer, solar_noon), 3),
    }
    for name, event in (("sunrise", sunrise), ("sunset", sunset)):
        try:
            when = event(observer, date=day, tzinfo=tz)
        except ValueError:
            result[name] = None
            result[f"{name}_azimuth_deg"] = None
        else:
            result[name] = when.isoformat()
            result[f"{name}_azimuth_deg"] = round(azimuth(observer, when), 3)
    return result


@mcp.tool
def analyze_site_sun_and_slope(
    latitude: Annotated[float, Field(ge=-90, le=90)],
    longitude: Annotated[float, Field(ge=-180, le=180)],
    rise_ft: Coordinate,
    run_ft: Positive,
    year: Annotated[int, Field(ge=1900, le=2100)] | None = None,
    timezone_name: str = "UTC",
) -> dict:
    """Calculate solstice solar angles and site grade.

    Supply an IANA time zone for local dates and times. Astral returns
    elevation above the horizon and azimuth clockwise from true north.
    Rise can be negative. Run must be the horizontal distance in feet.
    Sunrise and sunset can be absent at high latitudes.
    """
    try:
        tz = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Provide an IANA time zone such as America/Los_Angeles.") from exc
    if year is None:
        year = datetime.now(tz).year

    observer = Observer(latitude, longitude)
    seasons = {}
    solstices = ("summer", "winter") if latitude >= 0 else ("winter", "summer")
    for target, season in zip(solstices, ("summer", "winter")):
        # Meeus supplies the instant in TT. Subtract delta-T to obtain
        # approximate UTC before choosing the local calendar day.
        y, month, day, hour, minute, second = Sun.get_equinox_solstice(year, season).get_full_date()
        instant = datetime(y, month, day, hour, minute, tzinfo=timezone.utc)
        instant += timedelta(seconds=second - Epoch.tt2ut(y, month))
        seasons[target] = solar_events(observer, instant.astimezone(tz).date(), tz)

    signed_grade = rise_ft / run_ft
    return {
        "year": year,
        "timezone": timezone_name,
        "summer_solstice": seasons["summer"],
        "winter_solstice": seasons["winter"],
        "slope_percent": round(abs(signed_grade) * 100, 4),
        "signed_grade_percent": round(signed_grade * 100, 4),
        "slope_angle_deg": round(math.degrees(math.atan(signed_grade)), 4),
    }


class Hydrozone(BaseModel):
    name: Label
    area_sq_ft: Positive
    plant_factor: Annotated[float, Field(ge=0, le=1)]
    irrigation_efficiency: Annotated[float, Field(gt=0, le=1)]
    special_landscape_area: bool = False


@mcp.tool
def calculate_hydrozone_budget(
    eto_inches_per_year: Nonnegative,
    project_type: Literal["residential", "nonresidential"],
    hydrozones: Annotated[list[Hydrozone], Field(min_length=1, max_length=1000)],
    effective_precipitation_inches_per_year: Nonnegative = 0,
) -> dict:
    """Compare annual ETWU and MAWA under California MWELO § 493.3.

    Use Appendix C annual ETo and WUCOLS plant factors. Appendix A lists
    0.75 for overhead irrigation and 0.81 for drip irrigation. Apply
    effective precipitation (25% of annual precipitation) to MAWA only
    when the local agency uses that option.
    """
    if effective_precipitation_inches_per_year > eto_inches_per_year:
        raise ValueError("Effective precipitation must not exceed reference evapotranspiration.")

    area_regular = sum(z.area_sq_ft for z in hydrozones if not z.special_landscape_area)
    area_special = sum(z.area_sq_ft for z in hydrozones if z.special_landscape_area)
    regular_etaf = 0.55 if project_type == "residential" else 0.45
    net_eto = eto_inches_per_year - effective_precipitation_inches_per_year
    mawa = net_eto * 0.62 * (regular_etaf * area_regular + area_special)

    details = []
    annual_use = []
    for zone in hydrozones:
        etaf = zone.plant_factor / zone.irrigation_efficiency
        ewu = etaf * zone.area_sq_ft * eto_inches_per_year * 0.62
        annual_use.append(ewu)
        details.append({
            **zone.model_dump(),
            "etaf": round(etaf, 6),
            "ewu_gallons_per_year": round(ewu, 2),
        })
    etwu = math.fsum(annual_use)
    within_budget = etwu <= mawa or math.isclose(etwu, mawa, rel_tol=1e-12)
    return {
        "project_type": project_type,
        "regular_area_sq_ft": area_regular,
        "special_area_sq_ft": area_special,
        "regular_mawa_etaf": regular_etaf,
        "special_mawa_etaf": 1.0,
        "mawa_gallons_per_year": round(mawa, 2),
        "etwu_gallons_per_year": round(etwu, 2),
        "remaining_gallons_per_year": round(mawa - etwu, 2),
        "within_water_budget": within_budget,
        "hydrozones": details,
        "sources": [MWELO_SOURCE, MWELO_WORKSHEET],
    }


class PlanArea(BaseModel):
    name: Label
    kind: Literal["planting_bed", "hardscape", "lawn", "water_feature"]
    vertices: Annotated[list[Point], Field(min_length=3, max_length=200)]


class PlanPlant(BaseModel):
    name: Label
    center: Point
    canopy_diameter_ft: Positive


AREA_LAYERS = {
    "planting_bed": "PLANTING_BEDS",
    "hardscape": "HARDSCAPE",
    "lawn": "LAWN",
    "water_feature": "WATER_FEATURES",
}
LAYER_COLORS = {
    "SITE_BOUNDARY": 7,
    "PLANTING_BEDS": 34,
    "HARDSCAPE": 8,
    "LAWN": 3,
    "WATER_FEATURES": 5,
    "PLANTS": 94,
    "ANNOTATIONS": 2,
}


@mcp.tool
def generate_landscape_dxf(
    site_width_ft: Positive,
    site_length_ft: Positive,
    site_name: Label = "Landscape site plan",
    areas: Annotated[list[PlanArea], Field(max_length=500)] | None = None,
    plants: Annotated[list[PlanPlant], Field(max_length=2000)] | None = None,
) -> dict:
    """Generate and save a layered AutoCAD DXF concept plan in feet.

    The rectangular site starts at (0, 0). X points east and Y points north.
    Provide perimeter-ordered vertices for each area, and centers and canopy
    diameters for plants. Download the DXF from the returned HTTP path.
    """
    areas = areas or []
    plants = plants or []
    for area in areas:
        for x, y in area.vertices:
            if not (0 <= x <= site_width_ft and 0 <= y <= site_length_ft):
                raise ValueError(f"Area {area.name!r} extends outside the site.")
        if len(set(area.vertices)) < 3:
            raise ValueError(f"Area {area.name!r} needs at least three distinct vertices.")
        vertex_pairs = zip(area.vertices, area.vertices[1:] + area.vertices[:1])
        twice_area = math.fsum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in vertex_pairs)
        if twice_area == 0:
            raise ValueError(f"Area {area.name!r} needs a nonzero polygon area.")
    for plant in plants:
        x, y = plant.center
        if not (0 <= x <= site_width_ft and 0 <= y <= site_length_ft):
            raise ValueError(f"Plant {plant.name!r} has a center outside the site.")

    drawing = ezdxf.new("R2013", units=units.FT)
    for layer, color in LAYER_COLORS.items():
        drawing.layers.new(layer, dxfattribs={"color": color})
    model = drawing.modelspace()
    model.add_lwpolyline(
        [(0, 0), (site_width_ft, 0), (site_width_ft, site_length_ft), (0, site_length_ft)],
        close=True, dxfattribs={"layer": "SITE_BOUNDARY"},
    )
    text_height = min(site_length_ft, site_width_ft) * 0.025

    def label(text: str, position: Point, height: float = text_height) -> None:
        entity = model.add_text(text, dxfattribs={"height": height, "layer": "ANNOTATIONS"})
        entity.set_placement(position, align=TextEntityAlignment.LEFT)

    label(site_name, (0, site_length_ft + text_height))
    for area in areas:
        model.add_lwpolyline(
            area.vertices, close=True, dxfattribs={"layer": AREA_LAYERS[area.kind]},
        )
        label(area.name, area.vertices[0])
    for plant in plants:
        model.add_circle(plant.center, plant.canopy_diameter_ft / 2, dxfattribs={"layer": "PLANTS"})
        label(plant.name, plant.center, text_height * 0.8)
    north_x = site_width_ft + text_height * 2
    arrow_base = site_length_ft - text_height * 3
    arrow_tip = site_length_ft
    annotation = {"layer": "ANNOTATIONS"}
    model.add_line((north_x, arrow_base), (north_x, arrow_tip), dxfattribs=annotation)
    model.add_lwpolyline(
        [(north_x - text_height / 2, arrow_tip - text_height),
         (north_x, arrow_tip),
         (north_x + text_height / 2, arrow_tip - text_height)],
        dxfattribs=annotation,
    )
    label("N", (north_x - text_height / 3, arrow_tip + text_height / 2))
    drawing.set_modelspace_vport(
        height=site_length_ft + 8 * text_height,
        center=(site_width_ft / 2, site_length_ft / 2),
    )

    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"landscape-{uuid4().hex}.dxf"
    destination = PLAN_DIR / filename
    temporary = destination.with_suffix(".tmp")
    try:
        drawing.saveas(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "filename": filename,
        "file_path": str(destination),
        "download_path": f"/dxf/{filename}",
        "units": "feet",
        "layers": list(LAYER_COLORS),
        "area_count": len(areas),
        "plant_count": len(plants),
    }


@mcp.custom_route("/", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "Landscape Design", "mcp_endpoint": "/mcp"})


@mcp.custom_route("/dxf/{filename}", methods=["GET"])
async def download_dxf(request: Request) -> FileResponse | JSONResponse:
    filename = request.path_params["filename"]
    if re.fullmatch(r"landscape-[0-9a-f]{32}\.dxf", filename):
        path = PLAN_DIR / filename
        if path.is_file():
            return FileResponse(path, filename=filename, media_type="application/dxf")
    return JSONResponse({"error": "DXF file not found"}, status_code=404)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", 8000)))
    args = parser.parse_args()
    mcp.run(
        transport="streamable-http", host="127.0.0.1", port=args.port,
        path="/mcp", stateless_http=True, json_response=True, show_banner=False,
    )
