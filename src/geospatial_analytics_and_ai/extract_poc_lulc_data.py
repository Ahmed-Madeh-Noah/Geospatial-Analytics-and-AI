import argparse
import os

import ee


def get_gaul2_geometry_from_name(gaul2_dataset: str, gaul2_name: str) -> ee.Geometry:
    return (
        ee.FeatureCollection(gaul2_dataset)
        .filter(ee.Filter.equals("GAUL2_NAME", gaul2_name))
        .geometry()
    )


def main(gaul2_dataset: str, gaul2_name: str) -> None:
    geometry = get_gaul2_geometry_from_name(gaul2_dataset, gaul2_name)

    dw_image_collection: ee.ImageCollection = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(geometry)
        .select("label")
    )


if __name__ == "__main__":
    gcp_project_name = os.environ.get("GCP_PROJECT_NAME")
    assert gcp_project_name is not None
    gaul2_dataset = os.environ.get("GAUL2_DATASET")
    assert gaul2_dataset is not None

    parser = argparse.ArgumentParser()
    parser.add_argument("GAUL2 Name", type=str)
    args = parser.parse_args()
    gaul2_name = getattr(args, "GAUL2 Name")

    print(f"{ee.__version__=}")

    ee.Authenticate()
    ee.Initialize(project=gcp_project_name)

    main(gaul2_dataset, gaul2_name)
