"""Column definitions and event filters for the monthly panel."""

LOG_COLUMNS = [
    "dataset",
    "step",
    "unit",
    "input_rows",
    "output_rows",
    "affected_rows",
    "metric",
    "value",
    "note",
]

NEW_CORE = """
    sr_complaint_type IN ('Missed Collection (All Materials)', 'Dirty Conditions')
    OR (
        sr_complaint_type = 'Sanitation Condition'
        AND sr_descriptor = '15 Street Cond/Dump-Out/Drop-Off'
    )
"""

KEEP_SERVICE_REQUEST = """
    sr_complaint_type IS DISTINCT FROM 'Dirty Condition'
    OR sr_descriptor IS NOT DISTINCT FROM 'Trash'
"""

SERVICE_REQUEST_FILTERS = {
    "sr_core_count": "sr_core_type",
    "sr_noncore_count": "NOT sr_core_type",
    "sr_dirty_trash_count": (
        "sr_complaint_type = 'Dirty Condition' AND sr_descriptor = 'Trash'"
    ),
    "sr_dirty_conditions_count": "sr_complaint_type = 'Dirty Conditions'",
    "sr_missed_collection_count": (
        "sr_complaint_type IN "
        "('Missed Collection', 'Missed Collection (All Materials)')"
    ),
    "sr_illegal_dumping_count": "sr_complaint_type = 'Illegal Dumping'",
    "sr_sanitation_dumping_count": (
        "sr_complaint_type = 'Sanitation Condition' "
        "AND sr_descriptor = '15 Street Cond/Dump-Out/Drop-Off'"
    ),
    "sr_rodent_count": "sr_complaint_type = 'Rodent'",
    "sr_residential_disposal_count": (
        "sr_complaint_type = 'Residential Disposal Complaint'"
    ),
    "sr_litter_basket_complaint_count": (
        "sr_complaint_type = 'Litter Basket Complaint'"
    ),
    "sr_dumpster_complaint_count": "sr_complaint_type = 'Dumpster Complaint'",
    "sr_nearest_lot_count": "sr_bbl_source = 'nearest_lot'",
}

RODENT_FILTERS = {
    "rod_initial_count": "rod_inspection_type = 'Initial'",
    "rod_initial_active_count": (
        "rod_inspection_type = 'Initial' AND rod_rat_active"
    ),
    "rod_compliance_count": "rod_inspection_type = 'Compliance'",
    "rod_compliance_active_count": (
        "rod_inspection_type = 'Compliance' AND rod_rat_active"
    ),
    "rod_treatment_count": "rod_inspection_type = 'Treatments'",
    "rod_other_count": (
        "rod_inspection_type NOT IN ('Initial', 'Compliance', 'Treatments') "
        "OR rod_inspection_type IS NULL"
    ),
    "rod_nearest_lot_count": "rod_bbl_source = 'nearest_lot'",
}

PANEL_COLUMNS = [
    "bbl",
    "month",
    "month_of_year",
    "history_months",
    "sr_count",
    *SERVICE_REQUEST_FILTERS,
    "rod_count",
    *list(RODENT_FILTERS)[:-1],
    "rod_initial_active_rate",
    "rod_nearest_lot_count",
    "sr_core_count_prev_month",
    "sr_core_count_3m",
    "sr_core_count_12m",
    "rod_initial_count_12m",
    "rod_initial_active_count_12m",
    "rod_initial_active_rate_12m",
    *[
        column
        for horizon in (1, 2, 3)
        for column in (
            f"y_sr_count_next_{horizon}m",
            f"y_sr_core_count_next_{horizon}m",
            f"sr_label_observed_{horizon}m",
        )
    ],
    *[
        column
        for horizon in (1, 2, 3)
        for column in (
            f"y_rat_active_next_{horizon}m",
            f"rat_label_observed_{horizon}m",
        )
    ],
]
