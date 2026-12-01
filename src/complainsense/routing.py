"""Urgency Weighted Routing (UWR) and the resolution time simulation."""

import numpy as np

from . import config

DEPARTMENTS = {
    "Academic": ("Dean's Office", "Department Head", "Course Coordinator"),
    "Infrastructure": ("Facilities Management", "Maintenance Team", "Campus Services"),
    "Administrative": ("Registrar Office", "Administrative Office", "Student Affairs"),
    "Hostel": ("Hostel Warden", "Hostel Supervisor", "Hostel Staff"),
    "Library": ("Chief Librarian", "Library Staff", "Library Help Desk"),
    "Health": ("Medical Officer", "Campus Clinic", "Health Services"),
}

ROUTING_TABLE = {
    (category, level): queue
    for category, queues in DEPARTMENTS.items()
    for level, queue in zip(("High", "Medium", "Low"), queues)
}


def route(category: str, priority: str) -> str:
    """Map a predicted category and priority to a department queue."""
    return ROUTING_TABLE[(category, priority)]


def simulate(true_cat, pred_cat, true_pri, pred_pri) -> dict:
    """Compare manual triage with UWR under the service time assumptions in config."""
    true_pri, pred_pri = np.asarray(true_pri), np.asarray(pred_pri)
    true_cat, pred_cat = np.asarray(true_cat), np.asarray(pred_cat)
    manual = np.array([config.TRIAGE_DELAY_HOURS + config.SERVICE_HOURS[p] for p in true_pri])
    uwr = np.array([
        config.SERVICE_HOURS[p] + (config.REROUTE_PENALTY_HOURS if c != t else 0)
        for p, c, t in zip(pred_pri, pred_cat, true_cat)
    ])
    high = true_pri == "High"
    return {
        "route_correct": round(float(np.mean((pred_cat == true_cat) & (pred_pri == true_pri))) * 100, 2),
        "manual_h": round(float(manual.mean()), 2),
        "uwr_h": round(float(uwr.mean()), 2),
        "reduction": round(float((manual.mean() - uwr.mean()) / manual.mean() * 100), 1),
        "manual_high_h": round(float(manual[high].mean()), 2),
        "uwr_high_h": round(float(uwr[high].mean()), 2),
    }
