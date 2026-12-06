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
    #sim_dir = f"/home/ubuntu/workdir/datasets/datain_{args.year}_{args.month}_{args.day}"
    os.makedirs(sim_dir, exist_ok=True)

    output_filename = f"{sim_dir}/single_{args.year}_{args.month}_{args.day}.grib"
    if os.path.exists(output_filename):
        print(f"✅ File already exists: {output_filename}")
        sys.exit(0)

    try:
        client = cdsapi.Client()
        client.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable": [
                    "10m_u_component_of_wind", "10m_v_component_of_wind",
                    "2m_dewpoint_temperature", "2m_temperature",
                    "mean_sea_level_pressure", "sea_surface_temperature",
                    "surface_pressure", "total_precipitation",
                    "convective_precipitation", "skin_temperature",
                    "leaf_area_index_high_vegetation", "geopotential",
                    "land_sea_mask", "sea_ice_cover",
                    "soil_temperature_level_1", "soil_temperature_level_2",
                    "soil_temperature_level_3", "soil_temperature_level_4",
                    "soil_type", "surface_latent_heat_flux",
                    "top_net_solar_radiation_clear_sky", "snow_depth",
                    "volumetric_soil_water_layer_4", "volumetric_soil_water_layer_3",
                    "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_1"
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
    parser = argparse.ArgumentParser(description="Download ERA5 single-level data from CDS")
    parser.add_argument("--root" , required=True)
    parser.add_argument("--year", required=True)
    parser.add_argument("--month", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--mode", required=True, help="surface | pressure | both")
    args = parser.parse_args()
    main(args)

