"""Explicit representation definitions shared by optimization, CLI and plots."""
METHODS = {
    "bezier3": {"degree": 3, "family": "bezier", "continuity": 2, "label": "Cubic Bezier C2", "color": "#2468b4"},
    "bezier5": {"degree": 5, "family": "bezier", "continuity": 2, "label": "Quintic Bezier C2", "color": "#e1812c"},
    "bspline3": {"degree": 3, "family": "bspline", "continuity": 2, "label": "Cubic B-spline C2", "color": "#26914b"},
    "bspline5": {"degree": 5, "family": "bspline", "continuity": 4, "label": "Quintic B-spline C4", "color": "#9c52b0"},
    "minsnap7": {"degree": 7, "family": "minimum_snap", "continuity": 3, "label": "Minimum-snap polynomial", "color": "#ca3946"},
}
