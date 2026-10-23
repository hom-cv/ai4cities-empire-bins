# Building the BBL Monthly Dataset

`data-pipeline/build.py` reads the three existing clean Parquet tables, applies second-stage category and duplicate filtering, writes the retained event tables, and produces a modeling dataset with exactly one row per BBL per month. Complaint counts and DOHMH rat activity outcomes are separate targets for the first, second, and third future calendar months. Each target describes its own month, rather than a cumulative three-month outcome. Rat activity targets use initial inspection results only.

## Usage

Run the following command from the repository root:

```powershell
python data-pipeline/build.py --clean-dir "../data/data/clean" --output-dir "../data/data/final" --start-month 2020-01 --end-month 2026-09
```

Relative paths are resolved from the working directory where the command is launched. Absolute paths are also supported.

| Argument | Meaning |
|---|---|
| `--clean-dir` | Input directory containing the existing `pluto.parquet`, `sr311.parquet`, and `rodent.parquet` files. |
| `--output-dir` | New output directory. It must be absent or empty and must not equal, contain, or be nested within the clean input directory. |
| `--start-month` | First manually confirmed complete month, in `YYYY-MM` format. It is not inferred from the first event. |
| `--end-month` | Last manually confirmed complete month, in `YYYY-MM` format. It must not precede the start month. |

The current clean snapshot contains records for October 2026, but that month is incomplete, so this build uses January 2020 through September 2026. The script reads only the three clean tables. Users explicitly supply both endpoints; the script does not infer them from the first event or the current system month. Users must confirm that the source data fully covers this interval. Event tables alone cannot distinguish a genuine absence of events from missing upstream data, and lot-months without events within the declared interval are filled with zero counts.

Input validation also checks required columns, non-null and unique event IDs, non-null and unique PLUTO BBLs, and non-null Boolean core, rat activity, and duplicate flags. All three duplicate flag columns are required. The script does not automatically repair clean inputs that fail these checks.

## Cleaning Rules

`transform.py` handles initial BBL normalization, nearest-lot matching within 50 meters, initial deduplication, and generation of duplicate flags. `build.py` uses those existing results. It first applies the following 311 category rules; records kept by this table are still subject to the duplicate filters below:

| Condition | Row handling | `sr_core_type` |
|---|---|---|
| `Dirty Condition` with `sr_descriptor=Trash` | Keep | Unchanged |
| `Dirty Condition` with any other or null descriptor | Drop | Not applicable |
| `Rodent`, all descriptors | Keep, including Mouse Sighting and bite-related reports | Unchanged |
| `Missed Collection (All Materials)`, all descriptors | Keep | True |
| `Dirty Conditions` (plural), all descriptors | Keep | True |
| `Sanitation Condition` with descriptor `15 Street Cond/Dump-Out/Drop-Off` | Keep | True |
| All other records | Keep | Unchanged |

All string comparisons are exact and case-sensitive. Illegal postering and dog-related violations under the plural `Dirty Conditions` category are retained. Other candidate categories are not automatically reclassified as core. `Rodent` is a 311 complaint category and comes from a different source than the DOHMH inspection table.

The build then removes records using the existing duplicate flags:

| Dataset | Condition for removal | Log step |
|---|---|---|
| 311 | `sr_same_day_repeat=True` | `drop_same_day_repeat` |
| 311 | `sr_referred_duplicate=True`, among records remaining after the preceding step | `drop_referred_duplicate` |
| DOHMH | `rod_key_repeat=True` | `drop_key_repeat` |

For 311, category filtering precedes same-day filtering, which precedes resolution-description filtering. Each log step reports only records still present at that step, so overlaps are counted once. The two 311 flags use OR semantics: a record is removed when either flag is True. These rules also apply to the 311 Rodent category, regardless of descriptor.

Flags are not recalculated after filtering, and no replacement record is selected if another filter removes the first record in a duplicate group. The three flag columns remain in the event outputs, with False values for all retained records. Monthly counts, rolling features, rates, and targets are all recalculated from these filtered events. Complaint counts still represent retained service request records; these flag-based filters do not establish that every remaining record describes a distinct environmental problem.

For the current input snapshot, applying only these rules produces the following 311 counts:

| Step | Count |
|---|---:|
| Input records | 1,303,469 |
| Dropped `Dirty Condition` records with a non-Trash or null descriptor | 30,521 |
| Records remaining after category filtering | 1,272,948 |
| Dropped by `sr_same_day_repeat` after category filtering | 42,490 |
| Dropped by `sr_referred_duplicate` after same-day filtering | 73,729 |
| Retained records | 1,156,729 |
| Reclassified from non-core to core among retained records | 194,541 |
| Final core records | 1,085,872 |
| Final non-core records | 70,857 |

DOHMH retains 3,137,894 of 3,137,906 clean records after removing 12 records with `rod_key_repeat=True`. The clean PLUTO file is copied unchanged into the final directory. The 311 and DOHMH outputs retain their original columns and the values of records that survive the specified filters, except for the stated 311 core updates.

## Monthly Panel and Time Semantics

Output directory structure:

```text
final/
  pluto.parquet
  sr311.parquet
  rodent.parquet
  monthly_panel/
    2020.parquet
    2021.parquet
    ...
  build_log.csv
```

The three standalone tables support traceability and joins. Together, `monthly_panel/*.parquet` forms one logical monthly table. Each annual file has the same schema, with no additional year partition column. Static PLUTO attributes are stored separately and can be joined by BBL when needed.

The panel spans `--start-month` through `--end-month`, inclusive. It includes zero-event months even when the start month precedes the first event. The current dataset contains 858,284 PLUTO lots across 81 months, totaling 69,521,004 rows. The current PLUTO lot cohort is fixed across the panel; building construction years are not used to reconstruct historical lot existence. The current PLUTO snapshot is not a historical building register. When joining its static attributes for historical backtesting, separately assess whether those attributes would have been known at the prediction date.

After category and duplicate filtering, event tables retain surviving records with anomalous dates or unmatched lots. Only the monthly aggregation views apply the following additional exclusions, in this order:

1. Events with null or unparseable dates.
2. Events before the date floor: January 1, 2009 for DOHMH, and the specified `--start-month` for 311.
3. Historical events on or after the source date floor but before the panel start month.
4. Events after the last complete month, including the incomplete October in this snapshot and anomalous future dates.
5. Events whose BBL is absent from the current PLUTO cohort. This is determined by an actual BBL join, rather than relying solely on the existing `*_bbl_in_pluto` flags.

Exclusion counts are mutually exclusive and logged at each step. Eligible 311 and DOHMH events are aggregated separately by BBL and month before being joined to the complete monthly grid, preventing duplicate counts from a many-to-many join. Months without events have zero counts. Rates are NULL when there are no inspections; this does not imply an absence of rat activity.

For the current snapshot and declared period, 1,123,275 retained 311 records and 1,274,721 retained DOHMH records contribute to monthly statistics.

For a row with `month=2025-06-01`:

- Current-month statistics use June 2025.
- The three-month history window covers April through June. The 12-month window covers July 2024 through June 2025. Both include the current month.
- Complaint targets `next_1m`, `next_2m`, and `next_3m` contain the separate monthly counts for July, August, and September, respectively.
- Rat activity targets `next_1m`, `next_2m`, and `next_3m` use initial inspection outcomes in July, August, and September separately. Within each target month, any initial inspection with rat activity produces 1; initial inspections with no rat activity produce 0; and no initial inspections produce NULL.
- Availability is evaluated separately for each horizon. Targets beyond `--end-month` are NULL and must not be filled with zero.
- Each rat activity target also requires at least one initial inspection in its own target month. A missing inspection in one month does not invalidate another horizon. Compliance inspections and treatment activities do not establish rat target availability.
- Features requiring a complete three- or 12-month window are NULL when there is insufficient history. Zero-event months still count toward coverage.

By default, the script processes batches of 10,000 lots, computing each lot's complete time series before writing rows to their respective annual files. Annual storage therefore does not truncate rolling features or targets at year boundaries. DuckDB has a 2GB memory limit, and results are streamed through Arrow batches. The temporary spill directory is cleaned up on normal completion or an exception.

## All 47 Monthly Panel Columns

Counts and rolling count totals use int64; BBL uses string; month uses date; month-of-year uses int16; history length uses int32; rates use float64; rat activity targets use nullable int8; and availability flags use bool. NULL means a value cannot be calculated or has not been observed. It has a different meaning from numeric zero.

The previous `y_rat_active_next_month` and `rat_label_observed` columns are replaced by the explicit `_1m` fields below, followed by corresponding `_2m` and `_3m` fields. Consumers should update references to the old names. This changes the panel from 43 to 47 columns.

| Column | Meaning |
|---|---|
| `bbl` | Tax lot identifier and part of the unique key. It does not identify an individual building. |
| `month` | Month represented by the row, stored as its first calendar day. Together with `bbl`, it forms the unique key. |
| `month_of_year` | Calendar month from 1 to 12, representing seasonality. |
| `history_months` | Number of consecutive covered months from the panel start through the current month, inclusive. It is not the number of months with events. |
| `sr_count` | All eligible, retained 311 service requests in the current month. |
| `sr_core_count` | Current-month requests with `sr_core_type=True`. |
| `sr_noncore_count` | Current-month requests with `sr_core_type=False`. `sr_count = sr_core_count + sr_noncore_count`. |
| `sr_dirty_trash_count` | Current-month requests with type `Dirty Condition` and descriptor `Trash`. |
| `sr_dirty_conditions_count` | All current-month requests in the plural `Dirty Conditions` category. |
| `sr_missed_collection_count` | Combined current-month count of `Missed Collection` and `Missed Collection (All Materials)`, including all materials. |
| `sr_illegal_dumping_count` | Current-month `Illegal Dumping` requests. |
| `sr_sanitation_dumping_count` | Current-month requests with type `Sanitation Condition` and descriptor `15 Street Cond/Dump-Out/Drop-Off`. |
| `sr_rodent_count` | All current-month 311 `Rodent` requests, including reports other than rat sightings. This is not an inspection count. |
| `sr_residential_disposal_count` | Current-month `Residential Disposal Complaint` requests. |
| `sr_litter_basket_complaint_count` | Current-month `Litter Basket Complaint` requests. Requests to obtain a litter basket are excluded from this count. |
| `sr_dumpster_complaint_count` | All current-month `Dumpster Complaint` requests. |
| `sr_nearest_lot_count` | All eligible current-month 311 requests whose BBL source is `nearest_lot`, including both core and non-core requests. |
| `rod_count` | All eligible current-month DOHMH inspection or treatment activity records. |
| `rod_initial_count` | Current-month inspections with `rod_inspection_type=Initial`. |
| `rod_initial_active_count` | Current-month initial inspections with `rod_rat_active=True`, including inspections that also identify other issues. |
| `rod_compliance_count` | Current-month follow-up inspections with `rod_inspection_type=Compliance`. |
| `rod_compliance_active_count` | Current-month compliance inspections with `rod_rat_active=True`. |
| `rod_treatment_count` | Current-month activities with `rod_inspection_type=Treatments`. |
| `rod_other_count` | Current-month records outside Initial, Compliance, and Treatments, including Clean Ups, Stoppage, or null activity types. |
| `rod_initial_active_rate` | Current-month initial inspections with rat activity divided by all initial inspections. NULL when there are no initial inspections. |
| `rod_nearest_lot_count` | All eligible current-month DOHMH records whose BBL source is `nearest_lot`. |
| `sr_core_count_prev_month` | Core complaint count in the previous calendar month. NULL in the first panel month. |
| `sr_core_count_3m` | Sum of core complaints in the current month and the previous two months. NULL with fewer than three covered months. |
| `sr_core_count_12m` | Sum of core complaints in the current month and the previous 11 months. NULL with fewer than 12 covered months. |
| `rod_initial_count_12m` | Sum of initial inspections over the same 12-month window. NULL without a complete window. |
| `rod_initial_active_count_12m` | Sum of initial inspections with rat activity over the same 12-month window. NULL without a complete window. |
| `rod_initial_active_rate_12m` | Total initial inspections with rat activity divided by total initial inspections over the 12-month window. This is not the mean of monthly rates. NULL with an incomplete window or a zero denominator. |
| `y_sr_count_next_1m` | Total complaint count in the first future calendar month. NULL when that month is outside complete coverage. |
| `y_sr_core_count_next_1m` | Core complaint count in the first future calendar month. NULL when that month is outside complete coverage. |
| `sr_label_observed_1m` | True when the first future month is within the complete coverage interval. A fully covered month with zero complaints still has a valid target. |
| `y_sr_count_next_2m` | Total complaint count in the second future calendar month alone, rather than a cumulative two-month count. |
| `y_sr_core_count_next_2m` | Core complaint count in the second future calendar month alone. |
| `sr_label_observed_2m` | Whether the second future month has complete coverage; applies to both corresponding complaint targets. |
| `y_sr_count_next_3m` | Total complaint count in the third future calendar month alone, rather than a cumulative three-month count. |
| `y_sr_core_count_next_3m` | Core complaint count in the third future calendar month alone. |
| `sr_label_observed_3m` | Whether the third future month has complete coverage; applies to both corresponding complaint targets. |
| `y_rat_active_next_1m` | Initial inspection outcome in the first future calendar month: 1 if any initial inspection records rat activity; 0 if initial inspections occur but none record rat activity; NULL if no initial inspections occur or the target month is outside complete coverage. |
| `rat_label_observed_1m` | True when the first future month has complete coverage and the lot has at least one initial inspection in that month; otherwise False. |
| `y_rat_active_next_2m` | Initial inspection outcome in the second future calendar month alone, using the same 1/0/NULL rules. It does not combine outcomes from the first two months. |
| `rat_label_observed_2m` | True when the second future month has complete coverage and the lot has at least one initial inspection in that month; otherwise False. Independent of the other horizons. |
| `y_rat_active_next_3m` | Initial inspection outcome in the third future calendar month alone, using the same 1/0/NULL rules. It does not combine outcomes across the next three months. |
| `rat_label_observed_3m` | True when the third future month has complete coverage and the lot has at least one initial inspection in that month; otherwise False. Independent of the other horizons. |

For example, with complete coverage ending in September 2026, June rows have all three complaint horizons available; July rows have only the first and second; August rows have only the first; and September rows have no future targets available. These coverage boundaries also apply to rat targets, which additionally require an initial inspection in the corresponding target month. Even a June row can have a NULL rat target for a fully covered future month without an initial inspection. Lots without initial inspections are not assigned negative rat activity labels.

All `y_*` and `*_label_observed*` fields are for targets and training-sample selection only. They must not be used as prediction features. When splitting training, validation, and test data by time, check each horizon's target month against the information available at the training cutoff. Initial inspection results are subject to sampling bias: `y_rat_active_next_1m`, `y_rat_active_next_2m`, and `y_rat_active_next_3m` represent rat activity detected during an initial inspection in their respective months, rather than the true probability of rat activity across all lots.

## All 27 Columns in the 311 Event Table

Except for the specified row removals and updates to `sr_core_type`, columns and values are preserved from the clean input. Timestamp fields retain their input precision. Rewriting the file through DuckDB may change the physical Arrow representation of strings without changing their business meaning.

| Column | Meaning |
|---|---|
| `source` | Source identifier: 311. |
| `event_id` | Unique event identifier with a source prefix. |
| `event_date` | Complaint creation timestamp used for monthly aggregation. |
| `bbl` | Tax lot identifier parsed or matched during initial cleaning. |
| `sr_unique_key` | Original unique 311 service request identifier. |
| `sr_created_date` | Original complaint creation timestamp. |
| `sr_closed_date` | Closure timestamp. It may occur after the prediction date and is not included in prediction features. |
| `sr_agency` | Agency handling the request. |
| `sr_complaint_type` | Original complaint type, preserving singular and plural distinctions. |
| `sr_descriptor` | Second-level issue description. |
| `sr_descriptor_2` | Third-level description. It may contain nulls, N/A, identifiers, or free text and should not be treated as a fully standardized category field. |
| `sr_location_type` | Type of location. |
| `sr_address_type` | Address representation, such as a street address or intersection. |
| `sr_status` | Service request status. |
| `sr_resolution_description` | Handling or closure description. It is not used as a feature for historical predictions. |
| `sr_borough` | Original borough name. |
| `sr_incident_address` | Incident address. |
| `sr_incident_zip` | Incident ZIP code. |
| `sr_community_board` | Community board identifier. |
| `sr_latitude` | Incident latitude after initial cleaning. |
| `sr_longitude` | Incident longitude after initial cleaning. |
| `sr_bbl_original` | Originally reported BBL string. |
| `sr_bbl_source` | Method used to obtain the BBL, such as `reported`, `nearest_lot`, or null. `reported` does not guarantee a match to PLUTO. |
| `sr_bbl_in_pluto` | Whether the BBL existed in PLUTO during initial cleaning. |
| `sr_core_type` | Boolean core-category flag after applying the specified second-stage rules. |
| `sr_referred_duplicate` | Initial-cleaning flag for resolution descriptions containing `earlier complaint` or `duplicate`, matched without case sensitivity. True records are removed; retained values are False. |
| `sr_same_day_repeat` | Initial-cleaning flag for subsequent records with the same non-null BBL, complaint type, descriptor, and creation calendar day. True records are removed; retained values are False. |

## All 26 Columns in the DOHMH Event Table

`clean/rodent.parquet` is filtered to remove `rod_key_repeat=True` records. All columns and remaining values are retained, including anomalous dates, historical records, and unmatched events that are excluded from the monthly panel. Timestamp precision is preserved; rewriting through DuckDB may change the physical Arrow representation of strings.

| Column | Meaning |
|---|---|
| `source` | Source identifier: rodent. |
| `event_id` | Event ID generated by the initial pipeline with a source prefix. It is not the original work order number. |
| `event_date` | Inspection or treatment timestamp used for monthly aggregation. |
| `bbl` | Tax lot identifier after initial cleaning. |
| `rod_job_id` | Original job or task identifier. |
| `rod_inspection_type` | Activity type, such as Initial, Compliance, or Treatments. |
| `rod_inspection_date` | Original inspection timestamp. |
| `rod_result` | Inspection or treatment result. |
| `rod_observations` | Original observations. |
| `rod_boro_code` | Original numeric borough code. |
| `rod_block` | Original tax block identifier. |
| `rod_lot` | Original tax lot identifier. |
| `rod_bin` | Original building identification number (BIN). It is not an Empire Bin count. |
| `rod_house_number` | House number. |
| `rod_street_name` | Street name. |
| `rod_zip_code` | ZIP code. |
| `rod_borough` | Borough name. |
| `rod_latitude` | Latitude after initial cleaning. |
| `rod_longitude` | Longitude after initial cleaning. |
| `rod_bbl_original` | Originally reported BBL. |
| `rod_bbl_source` | `reported`, `constructed`, `nearest_lot`, or null. |
| `rod_bbl_in_pluto` | Whether the BBL existed in PLUTO during initial cleaning. |
| `rod_is_observation` | Whether the activity is Initial or Compliance. The build counts each activity type separately. |
| `rod_rat_active` | Rat activity flag generated during initial cleaning by checking whether the result contains Rat Activity. |
| `rod_failed_other` | Whether the result includes a failure for another reason. |
| `rod_key_repeat` | Initial-cleaning flag for subsequent records with the same job ID, activity type, full inspection timestamp, and BBL. True records are removed; retained values are False. |

## All 20 Columns in the PLUTO Table

`clean/pluto.parquet` is copied unchanged, with one row per BBL and attributes from the current snapshot.

| Column | Meaning |
|---|---|
| `bbl` | Tax lot identifier and unique key. |
| `pluto_landuse` | Land use classification code. |
| `pluto_bldgclass` | Building classification code. |
| `pluto_unitsres` | Residential units on the lot. It does not directly represent units in an individual building or Empire Bin eligibility. |
| `pluto_unitstotal` | Total units on the lot. |
| `pluto_bldgarea` | Total building area, retaining the original PLUTO units. |
| `pluto_builtfar` | Built floor area ratio. |
| `pluto_numfloors` | Number of floors. |
| `pluto_yearbuilt` | Construction year. It does not establish whether the lot existed in every historical month. |
| `pluto_borough` | Borough name. |
| `pluto_block` | Tax block identifier. |
| `pluto_lot` | Tax lot identifier. |
| `pluto_borocode` | Numeric borough code. |
| `pluto_address` | PLUTO address. |
| `pluto_zipcode` | ZIP code. |
| `pluto_latitude` | Latitude of the lot's representative point. |
| `pluto_longitude` | Longitude of the lot's representative point. |
| `pluto_cd` | Community District identifier. |
| `pluto_bct2020` | 2020 census tract identifier supplied by PLUTO, preserved as provided. It is not assumed to be a complete Census GEOID. |
| `pluto_version` | PLUTO release version; 26v2 for this snapshot. |

## All 9 Build Log Columns

`build_log.csv` uses UTF-8 encoding with a BOM for compatibility with Windows spreadsheet software. Each step is written and flushed immediately, preserving logs for completed steps if the build fails. An interrupted build may leave incomplete output files. Diagnose the failure and rerun into a new output directory; do not treat a failed build's directory as a complete dataset.

| Column | Meaning |
|---|---|
| `dataset` | Dataset associated with the step: 311, rodent, pluto, or panel. |
| `step` | Stable step name, including `drop_dirty_nontrash`, `drop_same_day_repeat`, `drop_referred_duplicate`, `drop_key_repeat`, `update_core`, and `unmatched_bbl`. |
| `unit` | Row unit: `events`, `lots`, `months`, `bbl_months`, or `events_to_bbl_months` for event-to-monthly aggregation. |
| `input_rows` | Input row count for the step. Batch-writing progress steps use the cumulative number of rows written. |
| `output_rows` | Output row count for the step. Aggregation changes the row grain, so the input-output difference does not represent deleted events. |
| `affected_rows` | Records deleted, excluded, or relabeled in the step; zero when no records are changed. |
| `metric` | Additional metric name, such as `core_rows`, `eligible_events`, `observed_sr_labels`, or `observed_rat_labels`. |
| `value` | Corresponding metric value, represented as text in the CSV. |
| `note` | Input path, month range, exclusion condition, or step description. |

The log records the specified month range and clean input path; 311 input counts, category filtering, both duplicate filters, and core changes; DOHMH duplicate filtering; retained PLUTO counts; monthly exclusions for both event sources; aggregation grain; batch-writing progress; output totals; event-count reconciliation; and target coverage for all three complaint and rat activity prediction horizons. Steps `label_coverage_1m/2m/3m` report complaint target availability; `rat_label_coverage_1m/2m/3m` report actual counts of True values in the corresponding rat availability fields. Rat coverage therefore requires an initial inspection and is not calculated from the number of lots and months alone. Duplicate-removal steps include their before, after, and affected counts, with the flag condition in `note`. The two 311 duplicate-removal counts are sequential and mutually exclusive, rather than independent totals of each flag in the input.

## Validation and Reading the Output

Run tests from the repository root:

```powershell
python -m unittest discover -s data-pipeline/tests -v
```

Tests create only clean inputs. They cover exact category filtering and preservation of other core flags, retention of all Rodent descriptors subject to duplicate filtering, all three duplicate filters, overlap-safe removal logs, required non-null Boolean duplicate flags, unchanged input files, zero counts for lots without events, null targets without initial inspections, three separate monthly complaint and rat activity targets with independent availability, multiple initial inspections within one target month, exclusion of compliance-only activity from rat targets, target changes after duplicate removal, targets and historical windows across year boundaries, target data types and observed-count logs, a one-month panel without future targets, month-range ordering, zero-event months before the first event, and output directory protection. The build also reconciles the total lot-by-month row count, summed monthly complaint counts, summed DOHMH record counts, and consistent column names across annual files.

Use DuckDB to query all years without loading the entire dataset into memory:

```python
import duckdb

con = duckdb.connect()
panel = con.read_parquet("../data/data/final/monthly_panel/*.parquet")
panel.filter("bbl = '1000010001'").order("month").show()
```

The separately exported `final/samples.csv` contains all BBL rows for June 2026 and the same 47 columns as the monthly panel. Its three complaint target months are July, August, and September 2026. Rat targets use initial inspections in those same months and remain empty CSV fields where no initial inspection is available. Inspection rates are also empty when their denominator is zero. Empty fields represent NULL, not zero.

The supplied month range is the user's declaration that the clean data has complete coverage. This build does not fix the upstream `extract.py` behavior that skips an existing current-month file, nor does it backfill 311 categories outside the download keywords. It does not train models or produce Empire Bin site selection scores.

The implementation uses [DuckDB window functions](https://duckdb.org/docs/lts/sql/functions/window_functions), [Arrow streaming export](https://www.duckdb.org/docs/current/guides/python/export_arrow), and [PyArrow ParquetWriter](https://arrow.apache.org/docs/python/parquet.html).
