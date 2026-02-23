"""
NuScenes dataset downloader.
Handles authentication and downloading of NuScenes mini dataset.
"""

import hashlib
import json
import os
import tarfile

import requests
from tqdm import tqdm


def login(username: str, password: str) -> str | None:
    """Authenticate with NuScenes Cognito endpoint and return an IdToken."""
    headers = {
        "Content-Type": "application/x-amz-json-1.1",
        "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth",
    }
    data = json.dumps(
        {
            "AuthFlow": "USER_PASSWORD_AUTH",
            "ClientId": "7fq5jvs5ffs1c50hd3toobb3b9",
            "AuthParameters": {"USERNAME": username, "PASSWORD": password},
            "ClientMetadata": {},
        }
    )
    response = requests.post(
        "https://cognito-idp.us-east-1.amazonaws.com/", headers=headers, data=data
    )
    if response.status_code == 200:
        return json.loads(response.content)["AuthenticationResult"]["IdToken"]
    return None


def download_file(url: str, save_file: str, md5: str) -> str:
    """Stream-download *url* to *save_file*, skipping if already present."""
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    if os.path.exists(save_file):
        print(f"File {os.path.basename(save_file)} exists. Skipping download.")
        return save_file

    response = requests.get(url, stream=True)
    file_size = int(response.headers.get("Content-Length", 0))
    progress = tqdm(
        total=file_size, unit="B", unit_scale=True, desc=os.path.basename(save_file)
    )
    with open(save_file, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                fh.write(chunk)
                progress.update(len(chunk))
    progress.close()
    return save_file


def extract(file_path: str, extract_to: str) -> None:
    """Extract a .tgz archive to *extract_to*."""
    print(f"Extracting {os.path.basename(file_path)}...")
    mode = "r:gz" if file_path.endswith("tgz") else "r"
    try:
        with tarfile.open(file_path, mode) as tar:
            tar.extractall(extract_to)
        print("Extraction complete.")
    except Exception as exc:
        print(f"Extraction failed: {exc}")


def download_nuscenes_mini(
    useremail: str,
    password: str,
    output_dir: str = "./nuscenes_data",
    region: str = "us",
) -> None:
    """
    Full pipeline: login → get presigned URL → download → extract.

    Parameters
    ----------
    useremail:  NuScenes account e-mail.
    password:   NuScenes account password.
    output_dir: Local directory where data will be stored.
    region:     NuScenes CDN region (e.g. 'us').
    """
    download_files = {
        "v1.0-mini.tgz": "9f74d45242a6743d86657a245350511e",
    }

    print(f"Logging in as {useremail}...")
    token = login(useremail, password)
    if not token:
        print("Login failed!")
        return

    headers = {"Authorization": f"Bearer {token}"}
    filename = "v1.0-mini.tgz"
    md5 = download_files[filename]

    print(f"Getting URL for {filename}...")
    api_url = (
        f"https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1/archives/v1.0"
        f"/{filename}?region={region}&project=nuScenes"
    )
    resp = requests.get(api_url, headers=headers)
    if resp.status_code != 200:
        print(f"Error {resp.status_code}: {resp.text}")
        return

    download_url = resp.json().get("url")
    save_path = os.path.join(output_dir, filename)
    download_file(download_url, save_path, md5)
    extract(save_path, output_dir)

    print("\nSUCCESS: Data are ready.")
    print(f"Data Root: {os.path.join(output_dir, 'v1.0-mini')}")
