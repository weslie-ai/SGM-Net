# Adapted local file helpers for the SGM-Net runtime, AGPL-3.0 license.

from pathlib import Path
from urllib import parse

from ultralytics.utils import LOGGER, TQDM, checks, url2file


def is_url(url, check=False):
    """Return whether a string is a URL; network existence checks are disabled."""
    try:
        result = parse.urlparse(str(url))
        return all((result.scheme, result.netloc)) and not check
    except Exception:
        return False


def delete_dsstore(path, files_to_delete=(".DS_Store", "__MACOSX")):
    """Delete common macOS archive metadata files under a directory."""
    for file in files_to_delete:
        for match in Path(path).rglob(file):
            match.unlink(missing_ok=True)


def zip_directory(directory, compress=True, exclude=(".DS_Store", "__MACOSX"), progress=True):
    """Zip a directory, excluding common metadata files."""
    from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory '{directory}' does not exist.")

    delete_dsstore(directory)
    zip_file = directory.with_suffix(".zip")
    compression = ZIP_DEFLATED if compress else ZIP_STORED
    files = [f for f in directory.rglob("*") if f.is_file() and all(x not in f.name for x in exclude)]
    with ZipFile(zip_file, "w", compression) as archive:
        for file in TQDM(files, desc=f"Zipping {directory}...", unit="file", disable=not progress):
            archive.write(file, file.relative_to(directory))
    return zip_file


def unzip_file(file, path=None, exclude=(".DS_Store", "__MACOSX"), exist_ok=False, progress=True):
    """Extract a local zip file and return the extracted directory."""
    from zipfile import BadZipFile, ZipFile, is_zipfile

    file = Path(file)
    if not (file.exists() and is_zipfile(file)):
        raise BadZipFile(f"File '{file}' does not exist or is not a valid zip file.")

    root = Path(path or file.parent)
    with ZipFile(file) as archive:
        members = [m for m in archive.namelist() if all(x not in m for x in exclude)]
        top_level = {Path(m).parts[0] for m in members if Path(m).parts}
        extract_root = root
        out_dir = root / next(iter(top_level)) if len(top_level) == 1 else root / file.stem

        if out_dir.exists() and any(out_dir.iterdir()) and not exist_ok:
            LOGGER.warning(f"WARNING: Skipping {file} extraction because {out_dir} is not empty.")
            return out_dir

        for member in TQDM(members, desc=f"Unzipping {file}...", unit="file", disable=not progress):
            if ".." in Path(member).parts:
                LOGGER.warning(f"Potentially insecure archive member skipped: {member}")
                continue
            archive.extract(member, extract_root)
    return out_dir


def _extract_if_requested(file, dir=None, unzip=True, delete=False, exist_ok=False, progress=True):
    file = Path(file)
    if not unzip:
        return file

    if file.suffix == ".zip":
        out = unzip_file(file, path=Path(dir or file.parent), exist_ok=exist_ok, progress=progress)
    elif file.suffix in {".tar", ".gz"}:
        import tarfile

        out = Path(dir or file.parent) / file.stem
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(file) as archive:
            archive.extractall(out)
    else:
        return file

    if delete:
        file.unlink(missing_ok=True)
    return out


def check_disk_space(url="", path=Path.cwd(), sf=1.5, hard=True):
    """Compatibility shim for callers that expect a disk-space check."""
    return True


def get_google_drive_file_info(link):
    """Google Drive downloads are unsupported in this runtime."""
    raise FileNotFoundError("Automatic Google Drive downloads are disabled. Download the file manually and pass a local path.")


def safe_download(
    url,
    file=None,
    dir=None,
    unzip=True,
    delete=False,
    curl=False,
    retry=3,
    min_bytes=1e0,
    exist_ok=False,
    progress=True,
):
    """Resolve or extract a local file; automatic remote downloads are disabled."""
    source = Path(str(url).strip().replace("'", ""))
    if source.exists():
        return _extract_if_requested(source, dir=dir, unzip=unzip, delete=delete, exist_ok=exist_ok, progress=progress)

    target = Path(file) if file else Path(dir or ".") / url2file(str(url))
    if target.exists():
        return _extract_if_requested(target, dir=dir, unzip=unzip, delete=delete, exist_ok=exist_ok, progress=progress)

    if str(url).lower().startswith(("http://", "https://")):
        raise FileNotFoundError(
            "Automatic remote downloads are disabled in this SGM-Net runtime. "
            f"Download '{url}' manually and pass the local file path."
        )

    raise FileNotFoundError(f"Local file not found: {url}")


def attempt_download_asset(file, **kwargs):
    """Resolve a local checkpoint path without searching remote model assets."""
    from ultralytics.utils import SETTINGS

    file = checks.normalize_model_path(str(file).strip().replace("'", ""))
    path = Path(file)
    if path.exists():
        return str(path)

    weights_path = SETTINGS["weights_dir"] / path
    if weights_path.exists():
        return str(weights_path)

    raise FileNotFoundError(f"Checkpoint not found: {file}")


def download(url, dir=Path.cwd(), unzip=True, delete=False, curl=False, threads=1, retry=3, exist_ok=False):
    """Resolve one or more local files into a directory; remote downloads are disabled."""
    out_dir = Path(dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    urls = [url] if isinstance(url, (str, Path)) else url
    return [
        safe_download(u, dir=out_dir, unzip=unzip, delete=delete, retry=retry, exist_ok=exist_ok, progress=threads <= 1)
        for u in urls
    ]
