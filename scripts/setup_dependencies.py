#!/usr/bin/env python3
"""Prepare Gugluu's pinned dependencies and generate a Premake project."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "Semantic-engine" / "vendor"
CORE_VENDOR = ROOT / "core" / "vendor"
BUILD = ROOT / "Build" / "Dependencies"
DOWNLOADS = BUILD / "downloads"

PREMAKE_VERSION = "5.0.0-beta8"
PREMAKE_ARCHIVE_SHA256 = {
    "premake-5.0.0-beta8-linux.tar.gz": "63edd3e7461eebdd45b500a3c7e8ad4e7a67d68f230010f9a97cbb71b4ec59c8",
    "premake-5.0.0-beta8-macosx-x64.tar.gz": "84b5fa5a432dcebdc3dd12e8677d10e38e5b32a3fe06d83ae68967e4f5e2db8a",
    "premake-5.0.0-beta8-macosx.tar.gz": "fa73a46f093fa6f17494a3d063421aa6cae3ea825a61c62dd59fc2f07a256d03",
    "premake-5.0.0-beta8-windows.zip": "e64ce2ed8778e0098f63674cca61fe33941b5f0c8d9a4afd651152bdea3758ab",
}

ONNX_VERSION = "1.31.1"
# ONNX Runtime's C API version equals the minor version (1.31.x -> 31).
ONNX_API_VERSION = ONNX_VERSION.split(".")[1]
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
OPENBLAS_VERSION = "0.3.34"
FAISS_VERSION = "1.15.1"
SPDLOG_VERSION = "1.17.0"
# TODO: pin this. Compute with:  python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" Build/Dependencies/downloads/spdlog-1.17.0.zip
SPDLOG_ARCHIVE_SHA256: str | None = None

MODEL_FILES = {
    "model.onnx": ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "tokenizer_config.json": ("tokenizer_config.json", "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b"),
    "special_tokens_map.json": ("special_tokens_map.json", "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"),
    "vocab.txt": ("vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
}

# The official NuGet package contains the native headers and binaries for
# each RID. This avoids relying on GitHub release assets.
ONNX_NUGET_ID = "microsoft.ml.onnxruntime"

_WINDOWS_ONNX_FILES = ["onnxruntime.dll", "onnxruntime.lib", "onnxruntime_providers_shared.dll"]
_LINUX_ONNX_FILES = ["libonnxruntime.so", "libonnxruntime_providers_shared.so"]
_MAC_ONNX_FILES = ["libonnxruntime.dylib", "libonnxruntime_providers_shared.dylib"]

ONNX_PLATFORMS = {
    ("Windows", "x86_64"): ("win-x64", _WINDOWS_ONNX_FILES),
    ("Windows", "aarch64"): ("win-arm64", _WINDOWS_ONNX_FILES),
    ("Linux", "x86_64"): ("linux-x64", _LINUX_ONNX_FILES),
    ("Linux", "aarch64"): ("linux-arm64", _LINUX_ONNX_FILES),
    ("Darwin", "arm64"): ("osx-arm64", _MAC_ONNX_FILES),
    ("Darwin", "x86_64"): ("osx-x64", _MAC_ONNX_FILES),
}

ONNX_INCLUDE_FILES = [
    "onnxruntime_c_api.h",
    "onnxruntime_cxx_api.h",
    "onnxruntime_cxx_inline.h",
]


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------

def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retry(action, description: str, attempts: int = 3):
    """Run a network action, retrying transient failures with backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            permanent = (
                isinstance(error, urllib.error.HTTPError)
                and error.code < 500
                and error.code != 429
            )
            if permanent or attempt == attempts:
                raise
            delay = 2 ** attempt
            print(f"{description} failed ({error}); retrying in {delay}s...")
            time.sleep(delay)


def download(
    url: str,
    destination: Path,
    expected_hash: str | None = None,
    algorithm: str = "sha256",
) -> Path:
    """Download url to destination, verifying a hex digest when one is given."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and (
        expected_hash is None or file_digest(destination, algorithm) == expected_hash
    ):
        return destination

    temporary = destination.with_suffix(destination.suffix + ".download")

    def attempt() -> None:
        temporary.unlink(missing_ok=True)
        print(f"Downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "Gugluu-build"})
        with urllib.request.urlopen(request, timeout=900) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)

    try:
        retry(attempt, f"Download of {url}")
        if expected_hash is not None and file_digest(temporary, algorithm) != expected_hash:
            raise RuntimeError(f"{algorithm.upper()} verification failed for {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def safe_destination(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"Archive contains an unsafe path: {name}")
    destination = (root / Path(*relative.parts)).resolve()
    if not destination.is_relative_to(root.resolve()):
        raise RuntimeError(f"Archive contains an unsafe path: {name}")
    return destination


def extract_archive(archive: Path, destination: Path) -> None:
    shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                safe_destination(destination, entry.filename)
            source.extractall(destination)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as source:
            members = source.getmembers()
            for member in members:
                safe_destination(destination, member.name)
                if not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"Archive contains an unsupported entry: {member.name}")
            if hasattr(tarfile, "data_filter"):
                source.extractall(destination, members=members, filter="data")
            else:
                source.extractall(destination, members=members)
        return
    raise RuntimeError(f"Unsupported dependency archive: {archive}")


def move_tree(source: Path, destination: Path) -> None:
    """Move a directory into place so a half-finished copy is never mistaken for a complete one."""
    temporary = destination.with_name(destination.name + ".installing")
    shutil.rmtree(temporary, ignore_errors=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(temporary))
    shutil.rmtree(destination, ignore_errors=True)
    temporary.replace(destination)


def run(command: list[str], description: str) -> None:
    print(f"{description}...")
    subprocess.run(command, cwd=ROOT, check=True)


def host_platform() -> tuple[str, str, str]:
    system = platform.system()
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64" if system == "Darwin" else "aarch64"
    else:
        raise RuntimeError(f"Unsupported processor: {platform.machine()}")
    platform_name = {"Windows": "windows", "Linux": "linux", "Darwin": "macosx"}.get(system)
    if platform_name is None:
        raise RuntimeError(f"Unsupported operating system: {system}")
    return system, arch, platform_name


# --------------------------------------------------------------------------
# NuGet (ONNX Runtime)
# --------------------------------------------------------------------------

def nuget_json(url: str) -> dict:
    """Fetch a NuGet V3 JSON resource without requesting gzip transfer encoding."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Gugluu-build",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
    )

    def attempt() -> dict:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        return retry(attempt, f"NuGet request {url}")
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"NuGet returned HTTP {error.code} while requesting {url}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not contact NuGet while requesting {url}: {error.reason}") from error
    except (UnicodeDecodeError, ValueError) as error:
        raise RuntimeError(f"NuGet returned invalid JSON from {url}") from error


def get_nuget_package_sha512(package_id: str, version: str) -> str:
    """
    Resolve the official SHA-512 (hex) of a package through NuGet's V3
    registration/catalog metadata. The flat-container .nupkg.sha512 URL is not
    a valid endpoint.
    """
    service_index = nuget_json("https://api.nuget.org/v3/index.json")

    registration_base = None
    for resource in service_index.get("resources", []):
        resource_types = resource.get("@type", [])
        if isinstance(resource_types, str):
            resource_types = [resource_types]
        if any(str(kind).startswith("RegistrationsBaseUrl") for kind in resource_types):
            registration_base = resource.get("@id")
            if registration_base:
                break

    if not registration_base:
        raise RuntimeError("NuGet service index does not advertise a registration resource")

    registration = nuget_json(f"{registration_base.rstrip('/')}/{package_id.lower()}/index.json")

    catalog_entry = None
    for page in registration.get("items", []):
        page_items = page.get("items")
        # Large registrations keep their leaves in external page documents.
        if page_items is None:
            page_url = page.get("@id")
            if not page_url:
                continue
            page_items = nuget_json(page_url).get("items", [])

        for leaf in page_items:
            entry = leaf.get("catalogEntry")
            if isinstance(entry, dict) and str(entry.get("version", "")).lower() == version.lower():
                catalog_entry = entry
                break
        if catalog_entry is not None:
            break

    if catalog_entry is None:
        raise RuntimeError(f"NuGet registration has no {package_id} version {version}")

    # Registration summaries may omit the hash; the catalog document has it.
    if not catalog_entry.get("packageHash") and catalog_entry.get("@id"):
        catalog_entry = nuget_json(catalog_entry["@id"])

    algorithm = str(catalog_entry.get("packageHashAlgorithm", "")).upper()
    encoded_hash = catalog_entry.get("packageHash")
    if algorithm != "SHA512" or not encoded_hash:
        raise RuntimeError(
            f"NuGet did not provide a SHA512 package hash for {package_id} {version} "
            f"(algorithm={algorithm or 'missing'})"
        )

    try:
        raw_hash = base64.b64decode(encoded_hash, validate=True)
    except (ValueError, binascii.Error) as error:
        raise RuntimeError(f"NuGet returned an invalid package hash for {package_id} {version}") from error

    if len(raw_hash) != hashlib.sha512().digest_size:
        raise RuntimeError(f"NuGet returned an invalid SHA512 hash length for {package_id} {version}")
    return raw_hash.hex()


def ensure_onnx_runtime(system: str, arch: str) -> None:
    platform_entry = ONNX_PLATFORMS.get((system, arch))
    if platform_entry is None:
        raise RuntimeError(f"No ONNX Runtime NuGet package for {system}/{arch}")

    rid, runtime_files = platform_entry
    onnx_dir = VENDOR / "ONNX"
    include_dir = onnx_dir / "include"
    lib_dir = onnx_dir / "lib"
    version_file = onnx_dir / "VERSION_NUMBER"

    api_header = include_dir / "onnxruntime_c_api.h"
    api_header_matches = api_header.is_file() and re.search(
        rf"#define\s+ORT_API_VERSION\s+{ONNX_API_VERSION}\b",
        api_header.read_text(encoding="utf-8", errors="ignore"),
    )

    if (
        version_file.is_file()
        and version_file.read_text(encoding="utf-8").strip() == ONNX_VERSION
        and api_header_matches
        and all((include_dir / name).is_file() for name in ONNX_INCLUDE_FILES)
        and all((lib_dir / name).is_file() for name in runtime_files)
    ):
        print(f"Using ONNX Runtime {ONNX_VERSION} ({rid})")
        return

    package_filename = f"{ONNX_NUGET_ID}.{ONNX_VERSION}.nupkg"
    package_url = (
        f"https://api.nuget.org/v3-flatcontainer/{ONNX_NUGET_ID}/{ONNX_VERSION}/{package_filename}"
    )
    archive = download(
        package_url,
        DOWNLOADS / package_filename,
        get_nuget_package_sha512(ONNX_NUGET_ID, ONNX_VERSION),
        algorithm="sha512",
    )

    package_staging = BUILD / "onnx-nuget-staging"
    install_staging = BUILD / "onnx-install-staging"
    try:
        extract_archive(archive, package_staging)

        # NuGet native packages use build/native/include. Keep the
        # buildTransitive fallback for package-layout compatibility.
        package_include = package_staging / "build" / "native" / "include"
        if not package_include.is_dir():
            package_include = package_staging / "buildTransitive" / "native" / "include"
        package_runtime = package_staging / "runtimes" / rid / "native"

        missing = [
            str(path.relative_to(package_staging))
            for path in (
                [package_include / name for name in ONNX_INCLUDE_FILES]
                + [package_runtime / name for name in runtime_files]
            )
            if not path.is_file()
        ]
        if missing:
            raise RuntimeError(
                "ONNX Runtime NuGet package is missing required files: " + ", ".join(missing)
            )

        # Assemble and validate the replacement before touching the
        # currently installed SDK.
        shutil.rmtree(install_staging, ignore_errors=True)
        staged_include = install_staging / "include"
        staged_lib = install_staging / "lib"
        shutil.copytree(package_include, staged_include)
        staged_lib.mkdir(parents=True, exist_ok=True)
        for filename in runtime_files:
            shutil.copy2(package_runtime / filename, staged_lib / filename)

        if not all((staged_include / name).is_file() for name in ONNX_INCLUDE_FILES):
            raise RuntimeError("Staged ONNX Runtime headers failed validation")
        if not all((staged_lib / name).is_file() for name in runtime_files):
            raise RuntimeError("Staged ONNX Runtime libraries failed validation")

        onnx_dir.mkdir(parents=True, exist_ok=True)
        # Drop the marker first so an interrupted swap is detected next run.
        version_file.unlink(missing_ok=True)
        try:
            shutil.rmtree(include_dir, ignore_errors=False) if include_dir.exists() else None
            shutil.rmtree(lib_dir, ignore_errors=False) if lib_dir.exists() else None
        except PermissionError as error:
            raise RuntimeError(
                "Could not replace the existing ONNX Runtime files. "
                "Close Visual Studio / any running Gugluu process and try again."
            ) from error
        staged_include.replace(include_dir)
        staged_lib.replace(lib_dir)

        # Write the version marker last, only after a complete installation.
        version_file.write_text(f"{ONNX_VERSION}\n", encoding="utf-8")
        print(f"Installed ONNX Runtime {ONNX_VERSION} ({rid})")
    finally:
        shutil.rmtree(package_staging, ignore_errors=True)
        shutil.rmtree(install_staging, ignore_errors=True)


def ensure_model() -> None:
    model_dir = VENDOR / "Model" / "all-MiniLM-L6-v2"
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, (remote_path, expected_hash) in MODEL_FILES.items():
        url = (
            "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
            f"{MODEL_REVISION}/{remote_path}"
        )
        download(url, model_dir / filename, expected_hash)


# --------------------------------------------------------------------------
# spdlog
# --------------------------------------------------------------------------

def ensure_spdlog() -> None:
    header = CORE_VENDOR / "spdlog" / "include" / "spdlog" / "spdlog.h"
    if header.is_file():
        print("Using vendored spdlog")
        return

    if SPDLOG_ARCHIVE_SHA256 is None:
        print("Warning: spdlog archive is not hash-pinned (set SPDLOG_ARCHIVE_SHA256).", file=sys.stderr)
    archive = download(
        f"https://codeload.github.com/gabime/spdlog/zip/refs/tags/v{SPDLOG_VERSION}",
        DOWNLOADS / f"spdlog-{SPDLOG_VERSION}.zip",
        SPDLOG_ARCHIVE_SHA256,
    )
    staging = BUILD / "spdlog-staging"
    try:
        extract_archive(archive, staging)
        source = staging / f"spdlog-{SPDLOG_VERSION}"
        if not (source / "include" / "spdlog" / "spdlog.h").is_file():
            raise RuntimeError("The spdlog archive did not contain its expected headers")
        move_tree(source, CORE_VENDOR / "spdlog")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"Installed spdlog {SPDLOG_VERSION}")


# --------------------------------------------------------------------------
# FAISS / OpenBLAS
# --------------------------------------------------------------------------

def dependency_layout(platform_name: str, arch: str, system: str) -> tuple[Path, Path, str, str]:
    if system == "Windows":
        return VENDOR / "FAISS", VENDOR / "openBLAS", ".lib", ""
    suffix = f"{platform_name}-{arch}"
    return VENDOR / "FAISS" / suffix, VENDOR / "openBLAS" / suffix, ".a", "lib"


def staged_artifacts(base: Path, config: str, library: str, header: str, version: str) -> bool:
    marker = base / config / ".gugluu-version"
    return (
        (base / config / "lib" / library).is_file()
        and (base / config / "include" / header).is_file()
        and marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == version
    )


def prepare_dependency_source(name: str, version: str, url: str, digest: str) -> Path:
    source = BUILD / "sources" / f"{name}-{version}"
    if (source / "CMakeLists.txt").is_file():
        return source

    archive = download(url, DOWNLOADS / f"{name}-{version}.tar.gz", digest)
    staging = BUILD / "sources" / f"{name}-extract"
    try:
        extract_archive(archive, staging)
        candidates = list(staging.glob(f"**/{name}-{version}/CMakeLists.txt"))
        if len(candidates) != 1:
            raise RuntimeError(f"{archive.name} did not contain exactly one expected source tree")
        move_tree(candidates[0].parent, source)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if not (source / "CMakeLists.txt").is_file():
        raise RuntimeError(f"Failed to prepare source tree for {name} {version}")
    return source


def find_cmake() -> str | None:
    cmake = shutil.which("cmake")
    if cmake:
        return cmake
    if platform.system() == "Windows":
        # Visual Studio bundles CMake even when it is not on PATH.
        program_files = os.environ.get("ProgramFiles(x86)")
        if program_files:
            vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            if vswhere.is_file():
                try:
                    found = subprocess.run(
                        [
                            str(vswhere), "-latest", "-products", "*", "-find",
                            r"Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
                        ],
                        capture_output=True, text=True, check=True,
                    ).stdout.strip().splitlines()
                except (OSError, subprocess.CalledProcessError):
                    found = []
                if found and Path(found[0]).is_file():
                    return found[0]
    return None


def cmake_build_install(
    cmake: str,
    label: str,
    source: Path,
    build_dir: Path,
    install_dir: Path,
    config: str,
    target: str,
    extra_args: list[str],
    system: str,
    jobs: int,
    keep_build: bool,
) -> None:
    args = [
        cmake,
        "-S", str(source),
        "-B", str(build_dir),
        f"-DCMAKE_BUILD_TYPE={config}",
        f"-DCMAKE_INSTALL_PREFIX={install_dir}",
        "-DCMAKE_INSTALL_LIBDIR=lib",  # some distros default to lib64, which Premake does not search
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
        *extra_args,
    ]
    if system == "Windows":
        runtime = "MultiThreadedDebugDLL" if config == "Debug" else "MultiThreadedDLL"
        args.append(f"-DCMAKE_MSVC_RUNTIME_LIBRARY={runtime}")
    run(args, f"Configure {label} {config}")
    run(
        [cmake, "--build", str(build_dir), "--config", config, "--target", target, "--parallel", str(jobs)],
        f"Build {label} {config}",
    )
    run([cmake, "--install", str(build_dir), "--config", config], f"Install {label} {config}")
    if not keep_build:
        shutil.rmtree(build_dir, ignore_errors=True)


def build_faiss_openblas(platform_name: str, arch: str, system: str, jobs: int, keep_build: bool) -> None:
    faiss_base, openblas_base, suffix, prefix = dependency_layout(platform_name, arch, system)
    configs = ("Debug", "Release")

    def openblas_config(config: str) -> str:
        return config.upper() if system == "Windows" else config

    def openblas_staged(config: str) -> bool:
        return staged_artifacts(
            openblas_base, openblas_config(config),
            f"{prefix}openblas{suffix}", "openblas/cblas.h",
            f"OpenBLAS {OPENBLAS_VERSION}",
        )

    def faiss_staged(config: str) -> bool:
        return staged_artifacts(
            faiss_base, config,
            f"{prefix}faiss{suffix}", "faiss/IndexFlat.h",
            f"FAISS {FAISS_VERSION}",
        )

    if all(openblas_staged(c) and faiss_staged(c) for c in configs):
        print(f"Using staged FAISS {FAISS_VERSION} and OpenBLAS {OPENBLAS_VERSION}")
        return

    cmake = find_cmake()
    if cmake is None:
        raise RuntimeError(
            "FAISS/OpenBLAS are missing. Install CMake and a C++ build toolchain to build them."
        )

    openblas_source = prepare_dependency_source(
        "OpenBLAS",
        OPENBLAS_VERSION,
        f"https://codeload.github.com/OpenMathLib/OpenBLAS/tar.gz/refs/tags/v{OPENBLAS_VERSION}",
        "cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed",
    )
    faiss_source = prepare_dependency_source(
        "faiss",
        FAISS_VERSION,
        f"https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/v{FAISS_VERSION}",
        "7b583010cc3c0a778b909a1beecbc5a4bd42f415d82af734b2c05d5eaaca0ffa",
    )

    for config in configs:
        openblas_install = openblas_base / openblas_config(config)
        faiss_install = faiss_base / config
        openblas_library = openblas_install / "lib" / f"{prefix}openblas{suffix}"
        openblas_include = openblas_install / "include" / "openblas"

        if not openblas_staged(config):
            cmake_build_install(
                cmake, "OpenBLAS", openblas_source,
                BUILD / "openblas-int" / config.lower(), openblas_install,
                config, "openblas_static",
                [
                    "-DBUILD_WITHOUT_LAPACK=OFF",
                    "-DC_LAPACK=ON",
                    "-DBUILD_WITHOUT_LAPACKE=OFF",
                    "-DBUILD_STATIC_LIBS=ON",
                    f"-DDYNAMIC_ARCH={'OFF' if system == 'Windows' else 'ON'}",
                    "-DFIXED_LIBNAME=ON",
                ],
                system, jobs, keep_build,
            )
            if not openblas_library.is_file() or not (openblas_include / "cblas.h").is_file():
                raise RuntimeError(f"OpenBLAS {config} did not install its library and headers")
            (openblas_install / ".gugluu-version").write_text(
                f"OpenBLAS {OPENBLAS_VERSION}\n", encoding="utf-8"
            )

        if faiss_staged(config):
            continue

        cmake_build_install(
            cmake, "FAISS", faiss_source,
            BUILD / "faiss-int" / config.lower(), faiss_install,
            config, "faiss",
            [
                f"-DCMAKE_PREFIX_PATH={openblas_install}",
                f"-DCMAKE_LIBRARY_PATH={openblas_install / 'lib'}",
                f"-DCMAKE_INCLUDE_PATH={openblas_include}",
                "-DBLA_VENDOR=OpenBLAS",
                f"-DBLAS_LIBRARIES={openblas_library}",
                f"-DLAPACK_LIBRARIES={openblas_library}",
                f"-DBLAS_INCLUDE_DIRS={openblas_include}",
                "-DFAISS_ENABLE_GPU=OFF",
                "-DFAISS_ENABLE_PYTHON=OFF",
                "-DFAISS_ENABLE_C_API=OFF",
                "-DFAISS_ENABLE_EXTRAS=OFF",
                "-DFAISS_ENABLE_MKL=OFF",
                "-DFAISS_ENABLE_SVS=OFF",
                "-DFAISS_ENABLE_METAL=OFF",
                "-DFAISS_OPT_LEVEL=generic",
            ],
            system, jobs, keep_build,
        )
        library = faiss_install / "lib" / f"{prefix}faiss{suffix}"
        header = faiss_install / "include" / "faiss" / "IndexFlat.h"
        if not library.is_file() or not header.is_file():
            raise RuntimeError(f"FAISS {config} did not install its library and headers")
        (faiss_install / ".gugluu-version").write_text(f"FAISS {FAISS_VERSION}\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Premake
# --------------------------------------------------------------------------

def premake_archive() -> str:
    system = platform.system()
    if system == "Windows":
        return f"premake-{PREMAKE_VERSION}-windows.zip"
    if system == "Linux":
        return f"premake-{PREMAKE_VERSION}-linux.tar.gz"
    if system == "Darwin":
        if platform.machine().lower() in ("x86_64", "amd64"):
            return f"premake-{PREMAKE_VERSION}-macosx-x64.tar.gz"
        return f"premake-{PREMAKE_VERSION}-macosx.tar.gz"
    raise RuntimeError(f"Premake is not available for {system}")


def premake_reports_pinned_version(command: str) -> bool:
    try:
        result = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return PREMAKE_VERSION in (result.stdout + result.stderr)


def find_premake() -> list[str]:
    executable_name = "premake5.exe" if os.name == "nt" else "premake5"
    local = ROOT / "Vendor" / "Bin" / "Premake" / executable_name

    if local.is_file() and premake_reports_pinned_version(str(local)):
        return [str(local)]

    # Only premake5 is considered: a "premake" on PATH is often the incompatible 4.x.
    on_path = shutil.which("premake5")
    if on_path and premake_reports_pinned_version(on_path):
        return [on_path]

    if platform.system() == "Linux" and platform.machine().lower() in ("aarch64", "arm64"):
        # The upstream release only ships an x86_64 Linux binary.
        if on_path:
            print(
                f"Warning: using {on_path}; it is not Premake {PREMAKE_VERSION}.",
                file=sys.stderr,
            )
            return [on_path]
        raise RuntimeError(
            f"No prebuilt Premake {PREMAKE_VERSION} exists for Linux ARM64. "
            "Build or install premake5 and put it on PATH."
        )

    filename = premake_archive()
    url = f"https://github.com/premake/premake-core/releases/download/v{PREMAKE_VERSION}/{filename}"
    archive = download(url, DOWNLOADS / filename, PREMAKE_ARCHIVE_SHA256.get(filename))
    staging = BUILD / "premake-staging"
    try:
        extract_archive(archive, staging)
        candidates = [
            path for path in staging.rglob("*")
            if path.is_file() and path.name.lower() in ("premake5", "premake5.exe")
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"{filename} did not contain exactly one Premake executable")
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[0], local)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if os.name != "nt":
        local.chmod(local.stat().st_mode | 0o111)
    return [str(local)]


def choose_generator(requested: str | None) -> str:
    if requested:
        return "gmake" if requested == "gmake2" else requested
    system = platform.system()
    if system == "Windows":
        choices = [
            ("vs2026", "Visual Studio 2026 (.slnx)"),
            ("vs2022", "Visual Studio 2022 (.sln)"),
            ("gmake", "GNU Make"),
        ]
        default = "vs2026"
    elif system == "Darwin":
        choices = [("xcode4", "Xcode"), ("gmake", "GNU Make")]
        default = "xcode4"
    else:
        choices = [("gmake", "GNU Make"), ("codelite", "CodeLite")]
        default = "gmake"

    if not sys.stdin.isatty():
        print(f"Non-interactive run; using default project format: {default}")
        return default

    print("Choose a project format:")
    for index, (_, label) in enumerate(choices, start=1):
        print(f"  {index}. {label}")

    valid = {choice for choice, _ in choices}
    aliases = {choice: choice for choice, _ in choices}
    aliases.update(
        {
            "vs": "vs2026",
            "visual studio": "vs2026",
            "make": "gmake",
            "gmake2": "gmake",
            "xcode": "xcode4",
        }
    )
    while True:
        answer = input(f"Select 1-{len(choices)} [default {default}]: ").strip()
        if not answer:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1][0]
        if aliases.get(answer.lower()) in valid:
            return aliases[answer.lower()]
        print("Enter a listed number or generator name.")


def validate_generator(generator: str, system: str) -> None:
    if generator in ("vs2026", "vs2022") and system != "Windows":
        raise RuntimeError("Visual Studio project generation is available only on Windows")
    if generator == "xcode4" and system != "Darwin":
        raise RuntimeError("Xcode project generation is available only on macOS")


def generate_project(generator: str) -> None:
    run(find_premake() + [generator], f"Generate {generator} project")
    if generator == "vs2026":
        solution = ROOT / "Gugluu.slnx"
        try:
            startup_projects = [
                project
                for project in ET.parse(solution).getroot().iter("Project")
                if project.get("DefaultStartup", "").lower() == "true"
            ]
        except ET.ParseError as error:
            raise RuntimeError(f"Premake generated an invalid {solution.name}") from error

        if (
            len(startup_projects) != 1
            or startup_projects[0].get("Path", "").replace("\\", "/").lower() != "gugluu/gugluu.vcxproj"
        ):
            raise RuntimeError(
                f"Premake did not mark Gugluu as the default startup project in {solution.name}"
            )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main() -> int:
    if sys.version_info < (3, 9):
        print("Python 3.9 or newer is required.", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(
        description="Check/install Gugluu dependencies and generate project files (does not build the app)."
    )
    parser.add_argument(
        "generator",
        nargs="?",
        choices=("vs2026", "vs2022", "gmake", "gmake2", "xcode4", "codelite"),
        help="project format; omit to choose from a prompt",
    )
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=max(1, min(os.cpu_count() or 4, 16)),
        help="parallel jobs for building FAISS/OpenBLAS (default: CPU count)",
    )
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="keep intermediate FAISS/OpenBLAS build directories (they are large)",
    )
    args = parser.parse_args()

    try:
        system, arch, platform_name = host_platform()
        generator = choose_generator(args.generator)
        validate_generator(generator, system)
        print("Preparing Gugluu dependencies...", flush=True)
        ensure_onnx_runtime(system, arch)
        ensure_model()
        ensure_spdlog()
        build_faiss_openblas(platform_name, arch, system, max(1, args.jobs), args.keep_build)
        print("Dependencies are ready.")
        generate_project(generator)
        return 0
    except (
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        urllib.error.URLError,
        http.client.HTTPException,
        tarfile.TarError,
        zipfile.BadZipFile,
        shutil.Error,
    ) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Project generation cancelled.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
