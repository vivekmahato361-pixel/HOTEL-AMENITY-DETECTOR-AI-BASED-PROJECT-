"""
Amenity Checklist Logic
------------------------
Compares the amenities a hotel listing CLAIMS to have against what was
ACTUALLY detected in the uploaded room photo, and produces a
match score plus a per-item checklist.
"""

from typing import List, Dict, Tuple


def build_checklist(claimed_amenities: List[str], detected_amenities: Dict[str, float]) -> Tuple[List[dict], float]:
    """
    Args:
        claimed_amenities: amenities the listing claims to have,
            e.g. ["Television", "Refrigerator / Mini-fridge", "Air Conditioner"]
        detected_amenities: output from detect_amenities(), e.g. {"Television": 0.81}

    Returns:
        checklist: list of dicts, one per claimed amenity:
            {"amenity": str, "found": bool, "confidence": float|None}
        match_score: percentage (0-100) of claimed amenities that were detected
    """
    checklist = []
    found_count = 0

    for amenity in claimed_amenities:
        if amenity in detected_amenities:
            checklist.append({
                "amenity": amenity,
                "found": True,
                "confidence": round(detected_amenities[amenity] * 100, 1),
            })
            found_count += 1
        else:
            checklist.append({
                "amenity": amenity,
                "found": False,
                "confidence": None,
            })

    match_score = round((found_count / len(claimed_amenities)) * 100, 1) if claimed_amenities else 0.0
    return checklist, match_score
