"""NYC Open Data dataset definitions and domain constants."""

from app.schemas.socrata import DatasetSchema

COMPLAINT_PATTERNS = (
    "RODENT",
    "DIRTY",
    "SANITATION",
    "MISSED COLLECTION",
    "DUMPING",
    "LITTER",
    "DISPOSAL",
    "DUMPSTER",
)

CORE_311_TYPES = frozenset(
    {
        "Dirty Condition",
        "Missed Collection",
        "Illegal Dumping",
        "Rodent",
        "Residential Disposal Complaint",
        "Litter Basket Complaint",
        "Dumpster Complaint",
    }
)

SCHEMAS = {
    "pluto": DatasetSchema(
        dataset_id="64uk-42ks",
        required_columns=(
            "landuse",
            "bldgclass",
            "unitsres",
            "unitstotal",
            "bldgarea",
            "builtfar",
            "numfloors",
            "yearbuilt",
            "borough",
            "block",
            "lot",
            "bbl",
            "borocode",
            "address",
            "zipcode",
            "latitude",
            "longitude",
            "cd",
            "bct2020",
            "version",
        ),
    ),
    "311": DatasetSchema(
        dataset_id="erm2-nwe9",
        required_columns=(
            "unique_key",
            "created_date",
            "closed_date",
            "agency",
            "complaint_type",
            "descriptor",
            "descriptor_2",
            "location_type",
            "address_type",
            "status",
            "resolution_description",
            "borough",
            "bbl",
            "incident_address",
            "incident_zip",
            "community_board",
            "latitude",
            "longitude",
        ),
    ),
    "rodent": DatasetSchema(
        dataset_id="p937-wjvj",
        required_columns=(
            "job_id",
            "inspection_type",
            "inspection_date",
            "result",
            "observations",
            "boro_code",
            "block",
            "lot",
            "bbl",
            "bin",
            "house_number",
            "street_name",
            "zip_code",
            "borough",
            "latitude",
            "longitude",
        ),
        optional_columns=("job_ticket_or_work_order_id", "approved_date"),
    ),
    "tonnage": DatasetSchema(
        dataset_id="ebb7-mvp5",
        required_columns=(
            "month",
            "borough",
            "communitydistrict",
            "refusetonscollected",
            "papertonscollected",
            "mgptonscollected",
        ),
        optional_columns=(
            "borough_id",
            "resorganicstons",
            "schoolorganictons",
            "leavesorganictons",
            "xmastreetons",
        ),
    ),
}
