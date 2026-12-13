#!/usr/bin/env python3
"""Install the build tree to this platform's local prefix, check what conflicts with it, and remove it again.

Prefixes: /usr/local on Linux, /opt/homebrew on macOS (the runtime paths compiled into the library), C:/MayaFlux on
Windows. Removal uses the build tree's install_manifest.txt and never touches a path outside the prefix. Writing
there needs sudo on Linux and an elevated shell on Windows. Uses only the standard library.
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OWNER = "MayaFlux"
PREFIXES = (("linux", "/usr/local"), ("darwin", "/opt/homebrew"), ("win32", "C:/MayaFlux"))


def default_prefix():
    for platform, prefix in PREFIXES:
        if sys.platform.startswith(platform):
            return prefix
    return None


def normal(path):
    return os.path.normcase(os.path.normpath(path))


def inside(path, prefix):
    candidate, base = normal(path), normal(prefix)
    return candidate != base and candidate.startswith(base + os.sep)


def read_manifest(build):
    manifest = build / "install_manifest.txt"
    if not manifest.is_file():
        return []
    return [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


def conflicts(prefix, entries):
    """What else holds this prefix or is found before it, as (path, why) pairs."""
    found = []
    if sys.platform.startswith("linux") and normal(prefix) != normal("/usr"):
        why = "a copy under /usr is found before " + prefix + " by find_package and by the loader"
        for libdir in ("/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu"):
            found += [(one, why) for one in glob.glob(f"{libdir}/libMayaFluxLib.so*")]
            found += [(one, why) for one in (f"{libdir}/cmake/{OWNER}", f"{libdir}/{OWNER}") if os.path.lexists(one)]
        found += [(one, why) for one in (f"/usr/include/{OWNER}", f"/usr/share/{OWNER}") if os.path.lexists(one)]
    if sys.platform == "darwin":
        why = "the Homebrew package writes the same prefix, and the runtime paths allow one install only"
        for pattern in ("Cellar/mayaflux*", "opt/mayaflux*"):
            found += [(one, why) for one in glob.glob(os.path.join(prefix, pattern))]
    version = os.path.join(prefix, "share", OWNER, ".version")
    if os.path.lexists(version) and normal(version) not in {normal(one) for one in entries}:
        found.append((version, "an install this build tree did not make owns this prefix"))
    return found


def owned_directories(entries, prefix):
    """Directories the install made for MayaFlux alone: any under a prefix named MayaFlux, else those named so."""
    dedicated = Path(prefix).name == OWNER
    found = set()
    for entry in entries:
        directory = Path(entry).parent
        while inside(str(directory), prefix):
            relative = Path(normal(str(directory))).relative_to(normal(prefix)).parts
            if dedicated or any(part.lower() == OWNER.lower() for part in relative):
                found.add(str(directory))
            directory = directory.parent
    return found


def refresh_loader():
    if sys.platform.startswith("linux") and os.geteuid() == 0:
        subprocess.run(["ldconfig"], check=False)


def remove(entries, prefix, apply):
    outside = [entry for entry in entries if not inside(entry, prefix)]
    if outside:
        print(f"{len(outside)} manifest paths are outside {prefix}, so nothing was removed. First: {outside[0]}\n"
              f"If the tree was installed elsewhere, pass that prefix with --prefix.", file=sys.stderr)
        return 1

    present = [entry for entry in entries if os.path.lexists(entry)]
    print(f"prefix: {prefix}")
    print(f"to remove: {len(present)}, already gone: {len(entries) - len(present)}")
    if not apply:
        print("dry run, nothing was removed. Run again with --apply.")
        return 0

    denied = []
    for entry in present:
        try:
            os.remove(entry)
        except OSError as error:
            print(f"cannot remove {entry}: {error}", file=sys.stderr)
            denied.append(entry)

    directories = owned_directories(entries, prefix)
    for directory in sorted(directories, key=lambda one: len(Path(one).parts), reverse=True):
        try:
            os.rmdir(directory)
        except OSError:
            pass
    refresh_loader()

    if denied:
        print(f"{len(denied)} files were not removed. Run again with the rights the install used "
              f"(sudo, or an elevated shell on Windows). First: {denied[0]}", file=sys.stderr)
        return 2

    left = sorted({os.path.join(where, name)
                   for directory in directories if os.path.isdir(directory)
                   for where, _, names in os.walk(directory) for name in names})
    print(f"removed {len(present)} files")
    if left:
        print(f"{len(left)} files remain under MayaFlux directories and were not in this manifest, for example:")
        for one in left[:10]:
            print(f"  {one}")
    return 0


def report_conflicts(found):
    for path, why in found:
        print(f"conflict: {path}\n  {why}")


def install(args, prefix, entries):
    if sys.platform == "darwin" and normal(prefix) != normal("/opt/homebrew"):
        print(f"warning: the runtime paths in the library are fixed to /opt/homebrew, not {prefix}", file=sys.stderr)

    found = conflicts(prefix, entries)
    report_conflicts(found)
    if found and not args.force:
        print("not installing. Remove the other install, or pass --force.", file=sys.stderr)
        return 1

    if args.clean and entries:
        code = remove(entries, prefix, True)
        if code != 0:
            return code

    command = ["cmake", "--install", str(args.build), "--prefix", prefix]
    if args.config:
        command += ["--config", args.config]
    print(" ".join(command), flush=True)
    code = subprocess.run(command, check=False).returncode
    if code == 0:
        refresh_loader()
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=("install", "uninstall", "check"))
    parser.add_argument("--build", type=Path, default=ROOT / "build", help="build tree (default: build)")
    parser.add_argument("--prefix", help="install prefix, instead of this platform's")
    parser.add_argument("--config", help="build configuration, for a multi config generator")
    parser.add_argument("--apply", action="store_true", help="uninstall: delete; without it nothing is removed")
    parser.add_argument("--clean", action="store_true", help="install: remove this tree's earlier install first")
    parser.add_argument("--force", action="store_true", help="install: go ahead despite a conflict")
    args = parser.parse_args()

    prefix = args.prefix or default_prefix()
    if not prefix:
        print("no default prefix for this platform, pass --prefix", file=sys.stderr)
        return 1

    entries = read_manifest(args.build)

    if args.action == "check":
        print(f"prefix: {prefix}")
        print(f"manifest: {len(entries)} files recorded by this build tree")
        found = conflicts(prefix, entries)
        report_conflicts(found)
        if not found:
            print("no conflicts")
        return 1 if found else 0

    if args.action == "install":
        return install(args, prefix, entries)

    if not entries:
        print(f"no manifest at {args.build / 'install_manifest.txt'}: nothing was installed from this build tree",
              file=sys.stderr)
        return 1
    return remove(entries, prefix, args.apply)


if __name__ == "__main__":
    sys.exit(main())
