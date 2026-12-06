import cdsapi
import argparse
from datetime import datetime, timedelta
import os
import sys

def create_date_range(year, month, day, delta=2):
    base = datetime(year=int(year), month=int(month), day=int(day))
    dates = [base + timedelta(days=i) for i in range(-delta, delta + 1)]
    return (
        sorted(set(str(d.year) for d in dates)),
        sorted(set(f"{d.month:02d}" for d in dates)),
        sorted(set(f"{d.day:02d}" for d in dates))
    )

def main(args):
    years, months, days = create_date_range(args.year, args.month, args.day)
    sim_dir = f"{args.root}/datasets/datain_{args.year}_{args.month}_{args.day}"
    #sim_dir = f"/kaggle/working/datain_{args.year}_{args.month}_{args.day}"
    os.makedirs(sim_dir, exist_ok=True)

    output_filename = f"{sim_dir}/pressure_{args.year}_{args.month}_{args.day}.grib"
    if os.path.exists(output_filename):
        print(f"✅ File already exists: {output_filename}")
        sys.exit(0)

    try:
        client = cdsapi.Client()
        client.retrieve(
            "reanalysis-era5-pressure-levels",
            {
                "product_type": "reanalysis",
                "variable": [
                    "geopotential", "relative_humidity", "specific_humidity",
                    "temperature", "u_component_of_wind", "v_component_of_wind"
                ],
                "pressure_level": [
                    "1", "2", "3", "5", "7", "10", "20", "30", "50", "70",
                    "100", "200", "300", "400", "500", "600", "650", "700",
                    "775", "800", "850", "875", "900", "925", "950", "975", "1000"
                ],
                "year": years,
                "month": months,
                "day": days,
                "time": ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00"],
                "format": "grib",
                "area": [40, -25, 15, 5]
            }
        ).download(output_filename)

        print(f"✅ Download complete: {output_filename}")

    except Exception as e:
        print(f"❌ Error during download: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ERA5 pressure-level data from CDS")
    parser.add_argument("--root", required=True)
    parser.add_argument("--year", required=True)
    parser.add_argument("--month", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--mode", required=True, help="surface | pressure | both")
    args = parser.parse_args()
    main(args)

