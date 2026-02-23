"""
NuScenes data-download helper script.

Usage
-----
    python download_data.py \
        --email    your@email.com \
        --password yourpassword \
        --output   ./nuscenes_data \
        --region   us

Credentials are **never** hard-coded; pass them at runtime.
"""

import argparse

from src.data.downloader import download_nuscenes_mini


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the NuScenes v1.0-mini dataset."
    )
    parser.add_argument("--email", required=True, help="NuScenes account e-mail.")
    parser.add_argument("--password", required=True, help="NuScenes account password.")
    parser.add_argument("--output", default="./nuscenes_data",
                        help="Local directory to save the dataset (default: ./nuscenes_data).")
    parser.add_argument("--region", default="us",
                        help="NuScenes CDN region (default: us).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_nuscenes_mini(
        useremail=args.email,
        password=args.password,
        output_dir=args.output,
        region=args.region,
    )
