import io
import re
import json
import time
import hashlib
import zipfile
import unicodedata
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import pandas as pd
import shapefile


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

RAW_DIR = ROOT / "data" / "raw" / "riceatlas"

OUT_DIR = (
    ROOT / "data" / "interim" / RUN_ID
)

REPORT_DIR = (
    ROOT / "reports" / "phase03b" / RUN_ID
)

for directory in [
    RAW_DIR,
    OUT_DIR,
    REPORT_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

DATAVERSE_API = (
    "https://dataverse.harvard.edu"
    "/api/access/datafile/"
)

REQUIRED_FILES = {
    2962597: "RiceCalendar_v1.zip",
    3775289: "RiceCalendar_v1_variables.tab",
    2962596: "RiceCalendar_v1.cpg"
}

PROVINCES = [
    "Hà Nội",
    "Hải Phòng",
    "Quảng Ninh",
    "Vĩnh Phúc",
    "Bắc Ninh",
    "Hải Dương",
    "Hưng Yên",
    "Thái Bình",
    "Hà Nam",
    "Nam Định",
    "Ninh Bình"
]


def normalize(value):

    if pd.isna(value):
        return ""

    value = str(value).lower().strip()

    value = value.replace("đ", "d")

    value = unicodedata.normalize(
        "NFD",
        value
    )

    value = "".join(
        character
        for character in value
        if unicodedata.category(character) != "Mn"
    )

    return re.sub(
        r"[^a-z0-9]+",
        "",
        value
    )


PROVINCE_MAP = {
    normalize(name): name
    for name in PROVINCES
}


def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def hash_file(path, algorithm="sha256"):

    digest = hashlib.new(algorithm)

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("=" * 65)
print("PHASE 03B - RICEATLAS CALENDAR COLLECTION")
print("=" * 65)


# ============================================================
# 2. VERIFY PHASE 03A
# ============================================================

print("\n[1/7] Checking previous phase...")

summaries = sorted(
    (
        ROOT
        / "reports"
        / "phase03a"
    ).glob("*/summary.json"),
    reverse=True
)

if not summaries:

    raise RuntimeError(
        "Phase 03A summary not found."
    )

with open(
    summaries[0],
    encoding="utf-8"
) as file:

    phase03a = json.load(file)

if not phase03a.get(
    "cultivation_numeric_checks_complete"
):

    raise RuntimeError(
        "Phase 03A requires review."
    )

print("Phase 03A: PASS")

metadata_files = sorted(
    RAW_DIR.glob("metadata_*.json"),
    reverse=True
)

if not metadata_files:

    raise RuntimeError(
        "RiceAtlas metadata not found."
    )

with open(
    metadata_files[0],
    encoding="utf-8"
) as file:

    metadata = json.load(file)

version = metadata[
    "data"
]["latestVersion"]

metadata_by_id = {}

for entry in version["files"]:

    datafile = entry["dataFile"]

    metadata_by_id[
        int(datafile["id"])
    ] = entry


# ============================================================
# 3. DOWNLOAD AND VERIFY SOURCE FILES
# ============================================================

def verify_file(path, file_info):

    if not path.exists():
        return False

    expected_size = file_info.get(
        "filesize"
    )

    if expected_size is not None:

        if (
            path.stat().st_size
            != int(expected_size)
        ):

            return False

    checksum = file_info.get(
        "checksum",
        {}
    )

    checksum_type = (
        checksum.get("type", "")
        .lower()
        .replace("-", "")
    )

    checksum_value = checksum.get(
        "value"
    )

    if (
        checksum_value
        and checksum_type
        in hashlib.algorithms_available
    ):

        actual = hash_file(
            path,
            checksum_type
        )

        if actual.lower() != checksum_value.lower():
            return False

    if path.suffix.lower() == ".zip":

        if not zipfile.is_zipfile(path):
            return False

    return True


def download_file(
    file_id,
    filename,
    file_info
):

    output = RAW_DIR / filename

    if verify_file(output, file_info):

        print(
            "  Verified cached file:",
            filename
        )

        return output

    url = DATAVERSE_API + str(file_id)

    temporary = output.with_suffix(
        output.suffix + ".part"
    )

    last_error = None

    for attempt in range(1, 4):

        try:

            request = Request(
                url,
                headers={
                    "User-Agent":
                        "CropYieldTFT-Research/1.0"
                }
            )

            downloaded = 0
            progress_mark = 0

            expected = int(
                file_info.get(
                    "filesize",
                    0
                )
            )

            with urlopen(
                request,
                timeout=180
            ) as response:

                with open(
                    temporary,
                    "wb"
                ) as file:

                    while True:

                        chunk = response.read(
                            1024 * 1024
                        )

                        if not chunk:
                            break

                        file.write(chunk)

                        downloaded += len(chunk)

                        if (
                            downloaded - progress_mark
                            >= 10 * 1024 * 1024
                        ):

                            if expected > 0:

                                percent = (
                                    downloaded
                                    / expected
                                    * 100
                                )

                                print(
                                    f"  Downloading: "
                                    f"{percent:.1f}%",
                                    flush=True
                                )

                            else:

                                print(
                                    f"  Downloaded "
                                    f"{downloaded / 1048576:.1f} MB",
                                    flush=True
                                )

                            progress_mark = downloaded

            if not verify_file(
                temporary,
                file_info
            ):

                raise RuntimeError(
                    "Downloaded file verification failed."
                )

            if filename.lower().endswith(".zip"):

                if not zipfile.is_zipfile(
                    temporary
                ):

                    raise RuntimeError(
                        "Downloaded archive is not ZIP."
                    )

            temporary.replace(output)

            print(
                "  Download verified:",
                filename
            )

            return output

        except Exception as exc:

            last_error = exc

            print(
                f"  Attempt {attempt}: {exc}"
            )

            if attempt < 3:
                time.sleep(5 * attempt)

    raise RuntimeError(
        f"Download failed: {filename}. "
        f"Last error: {last_error}"
    )


print("\n[2/7] Downloading RiceAtlas files...")

downloaded_files = {}
manifest = []
optional_failures = []

for file_id, filename in REQUIRED_FILES.items():

    print("\nFile:", filename)

    entry = metadata_by_id.get(file_id)

    if not entry:

        raise RuntimeError(
            f"File ID not found: {file_id}"
        )

    if entry.get("restricted", False):

        raise RuntimeError(
            f"File is restricted: {filename}"
        )

    file_info = entry["dataFile"]

    if file_info.get("filename") != filename:

        raise RuntimeError(
            f"Unexpected filename for {file_id}"
        )

    try:

        local_path = download_file(
            file_id,
            filename,
            file_info
        )

    except Exception as exc:

        # The calendar archive is required.
        # Dictionary and encoding files are supplemental.

        if filename.endswith(".zip"):
            raise

        optional_failures.append({
            "filename": filename,
            "error": str(exc)
        })

        print(
            "Optional file requires review:",
            filename
        )

        continue

    downloaded_files[filename] = local_path

    manifest.append({
        "dataset_doi":
            "10.7910/DVN/JE6R2R",
        "file_id": file_id,
        "filename": filename,
        "path": str(local_path),
        "size_bytes": local_path.stat().st_size,
        "sha256": hash_file(local_path),
        "source_url": (
            DATAVERSE_API + str(file_id)
        ),
        "source_checksum": file_info.get(
            "checksum"
        )
    })

save_json(
    manifest,
    REPORT_DIR / "source_manifest.json"
)

save_json(
    optional_failures,
    REPORT_DIR / "optional_download_issues.json"
)


# ============================================================
# 4. INSPECT ZIP ARCHIVE
# ============================================================

print("\n[3/7] Inspecting ZIP archive...")

zip_path = downloaded_files[
    "RiceCalendar_v1.zip"
]

all_tables = []
encoding_records = []

with zipfile.ZipFile(zip_path) as archive:

    corrupted = archive.testzip()

    if corrupted:

        raise RuntimeError(
            f"Corrupted ZIP member: {corrupted}"
        )

    members = archive.infolist()

    inventory = pd.DataFrame([
        {
            "filename": member.filename,
            "size_bytes": member.file_size,
            "compressed_bytes":
                member.compress_size
        }
        for member in members
    ])

    save_csv(
        inventory,
        REPORT_DIR / "zip_inventory.csv"
    )

    print(
        inventory[["filename", "size_bytes"]]
        .to_string(index=False)
    )

    dbf_files = [

        member.filename

        for member in members

        if (
            member.filename.lower()
            .endswith(".dbf")
        )

        and "__macosx/" not in (
            member.filename.lower()
        )
    ]

    if not dbf_files:

        raise RuntimeError(
            "No DBF attribute table found."
        )


    # ========================================================
    # 5. READ ATTRIBUTE TABLES
    # ========================================================

    print("\n[4/7] Reading shapefile attributes...")

    encoding_candidates = []

    external_cpg = downloaded_files.get(
        "RiceCalendar_v1.cpg"
    )

    if external_cpg:

        cpg_value = external_cpg.read_text(
            encoding="ascii",
            errors="replace"
        ).strip()

        if cpg_value:
            encoding_candidates.append(
                cpg_value
            )

    encoding_candidates.extend(
        [
            "utf-8",
            "cp1252",
            "latin1"
        ]
    )

    for dbf_name in dbf_files:

        print("\nReading:", dbf_name)

        dbf_data = archive.read(dbf_name)

        table = None
        used_encoding = None

        for encoding in encoding_candidates:

            try:

                reader = shapefile.Reader(
                    dbf=io.BytesIO(dbf_data),
                    encoding=encoding
                )

                fields = [
                    field[0]
                    for field in reader.fields[1:]
                ]

                records = [
                    list(record)
                    for record in reader.records()
                ]

                reader.close()

                table = pd.DataFrame(
                    records,
                    columns=fields
                )

                used_encoding = encoding

                break

            except (
                UnicodeDecodeError,
                LookupError
            ):

                continue

        if table is None:

            raise RuntimeError(
                f"Cannot read DBF: {dbf_name}"
            )

        table.insert(
            0,
            "_record_index",
            range(len(table))
        )

        table.insert(
            0,
            "_source_dbf",
            dbf_name
        )

        encoding_records.append({
            "filename": dbf_name,
            "encoding": used_encoding,
            "rows": len(table),
            "fields": list(table.columns)
        })

        all_tables.append(table)

        print(
            "Total rows:",
            len(table)
        )

        print(
            "Encoding:",
            used_encoding
        )

        print(
            "Fields:",
            list(table.columns)
        )

save_json(
    encoding_records,
    REPORT_DIR / "attribute_schema.json"
)

global_calendar = pd.concat(
    all_tables,
    ignore_index=True
)

save_csv(
    global_calendar,
    OUT_DIR / "riceatlas_global_attributes.csv"
)


# ============================================================
# 6. IDENTIFY VIETNAM RECORDS
# ============================================================

print("\n[5/7] Filtering Vietnam records...")

country_fields = [

    column

    for column in global_calendar.columns

    if (
        normalize(column).startswith("country")
        or normalize(column).startswith("cntry")
        or normalize(column).startswith("iso")
    )
]

if not country_fields:

    country_fields = [

        column

        for column in global_calendar.columns

        if not column.startswith("_")
    ]

country_mask = pd.Series(
    False,
    index=global_calendar.index
)

matched_country_fields = []
country_values = []

for column in country_fields:

    normalized = global_calendar[
        column
    ].map(normalize)

    mask = normalized.isin(
        ["vietnam", "vnm", "vietnamsocialistrepublicof"]
    )

    if mask.any():

        country_mask |= mask

        matched_country_fields.append(
            column
        )

    if (
        normalize(column).startswith("country")
        or normalize(column).startswith("cntry")
        or normalize(column).startswith("iso")
    ):

        for value in global_calendar[
            column
        ].dropna().unique():

            country_values.append({
                "field": column,
                "value": value
            })

save_csv(
    pd.DataFrame(
        country_values,
        columns=["field", "value"]
    ),
    REPORT_DIR / "country_values.csv"
)

vietnam = global_calendar.loc[
    country_mask
].copy()

save_csv(
    vietnam,
    OUT_DIR / "riceatlas_vietnam_attributes.csv"
)

print(
    "Global records:",
    len(global_calendar)
)

print(
    "Vietnam records:",
    len(vietnam)
)

print(
    "Matched country fields:",
    matched_country_fields
)


# ============================================================
# 7. INSPECT PROVINCE AND SEASON FIELDS
# ============================================================

print("\n[6/7] Inspecting province and season fields...")

region_fields = [

    column

    for column in vietnam.columns

    if any(
        term in normalize(column)

        for term in [
            "region",
            "province",
            "admin",
            "adm1",
            "adm2",
            "district",
            "subnational"
        ]
    )
]

calendar_fields = [

    column

    for column in vietnam.columns

    if any(

        term in normalize(column)

        for term in [
            "plant",
            "harv",
            "crop",
            "season",
            "name"
        ]
    )
]

region_values = []

for column in region_fields:

    for value in vietnam[
        column
    ].dropna().unique():

        region_values.append({
            "field": column,
            "region_value": value
        })

region_df = pd.DataFrame(
    region_values,
    columns=[
        "field",
        "region_value"
    ]
)

save_csv(
    region_df,
    REPORT_DIR / "vietnam_region_values.csv"
)

match_rows = []
province_candidates = []

for province in PROVINCES:

    province_id = normalize(province)

    match_mask = pd.Series(
        False,
        index=vietnam.index
    )

    matched_fields = []

    for column in region_fields:

        normalized = vietnam[
            column
        ].map(normalize)

        field_match = normalized.isin([
            province_id,
            province_id + "province",
            province_id + "city",
            "provinceof" + province_id
        ])

        if field_match.any():

            match_mask |= field_match

            matched_fields.append(column)

    candidates = vietnam.loc[
        match_mask
    ].copy()

    candidates.insert(
        0,
        "province_candidate",
        province
    )

    if not candidates.empty:

        province_candidates.append(
            candidates
        )

    match_rows.append({
        "province": province,
        "matched_rows": len(candidates),
        "matched_fields":
            "|".join(matched_fields),
        "status": (
            "EXACT_NAME_CANDIDATE"
            if len(candidates) > 0
            else "REVIEW_REQUIRED"
        )
    })

match_report = pd.DataFrame(
    match_rows
)

save_csv(
    match_report,
    REPORT_DIR / "province_match_report.csv"
)

if province_candidates:

    candidates_df = pd.concat(
        province_candidates,
        ignore_index=True
    )

else:

    candidates_df = pd.DataFrame(
        columns=[
            "province_candidate"
        ] + list(vietnam.columns)
    )

save_csv(
    candidates_df,
    OUT_DIR / "riceatlas_province_candidates.csv"
)

preview_columns = list(dict.fromkeys(
    [
        "_record_index"
    ] + region_fields + calendar_fields
))

save_csv(
    vietnam[preview_columns],
    REPORT_DIR / "vietnam_calendar_preview.csv"
)

print(
    "\nRegion fields:",
    region_fields
)

print(
    "\nCalendar fields:",
    calendar_fields
)

print(
    "\nPROVINCE MATCH REPORT:"
)

print(
    match_report.to_string(
        index=False
    )
)

if not region_df.empty:

    print(
        "\nREGION VALUES:"
    )

    print(
        region_df.head(80).to_string(
            index=False
        )
    )

if not vietnam.empty:

    print(
        "\nVIETNAM CALENDAR PREVIEW:"
    )

    print(
        vietnam[preview_columns]
        .head(35)
        .to_string(index=False)
    )


# ============================================================
# 8. INSPECT DATA DICTIONARY
# ============================================================

dictionary = downloaded_files.get(
    "RiceCalendar_v1_variables.tab"
)

if dictionary is not None:

    dictionary_text = dictionary.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    (
        REPORT_DIR
        / "riceatlas_data_dictionary.txt"
    ).write_text(
        dictionary_text,
        encoding="utf-8"
    )

    print("\nRICEATLAS DATA DICTIONARY:")
    print(dictionary_text[:10000])


# ============================================================
# 9. FINAL REPORT
# ============================================================

print("\n[7/7] FINAL RESULTS")
print("=" * 65)

matched_provinces = int(
    (
        match_report["matched_rows"] > 0
    ).sum()
)

summary = {
    "dataset": "RiceAtlas",
    "doi": "10.7910/DVN/JE6R2R",
    "dataset_version": version.get(
        "versionNumber"
    ),
    "dataset_version_minor": version.get(
        "versionMinorNumber"
    ),
    "downloaded_files": len(
        downloaded_files
    ),
    "optional_download_failures": len(
        optional_failures
    ),
    "zip_integrity_pass": True,
    "dbf_tables": len(all_tables),
    "global_records": len(global_calendar),
    "vietnam_records": len(vietnam),
    "country_fields": matched_country_fields,
    "region_fields": region_fields,
    "calendar_fields": calendar_fields,
    "target_provinces": len(PROVINCES),
    "exact_name_candidate_provinces":
        matched_provinces,
    "unmatched_provinces":
        len(PROVINCES) - matched_provinces,
    "province_candidate_rows":
        len(candidates_df),
    "calendar_season_mapping_verified":
        False,
    "is_annual_observed_calendar":
        False,
    "soil_data_collected":
        False,
    "output_path": str(OUT_DIR),
    "report_path": str(REPORT_DIR)
}

save_json(
    summary,
    REPORT_DIR / "summary.json"
)

print(
    "Downloaded files:",
    len(downloaded_files)
)

print(
    "ZIP integrity: PASS"
)

print(
    "Global records:",
    len(global_calendar)
)

print(
    "Vietnam records:",
    len(vietnam)
)

print(
    "Exact province candidates:",
    matched_provinces,
    "/",
    len(PROVINCES)
)

print(
    "Calendar fields:",
    len(calendar_fields)
)

print(
    "\nData:",
    OUT_DIR
)

print(
    "Reports:",
    REPORT_DIR
)

if len(vietnam) > 0:

    print(
        "\nSTATUS: RICEATLAS INVENTORY "
        "AND VIETNAM EXTRACTION COMPLETE"
    )

    print(
        "NEXT: VERIFY PROVINCE AND SEASON MAPPING"
    )

else:

    print(
        "\nSTATUS: VIETNAM FILTER REVIEW REQUIRED"
    )

print("=" * 65)

