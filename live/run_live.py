#!/usr/bin/env python3
"""Drive live code in a Host application and report what works.

See README.md. Uses only the standard library and runs on Linux, macOS and
Windows.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
HOST_FILES = ("user_project.hpp", "live_types.hpp", "live_matrix.hpp")

PRELUDE = (
    'void T(const char* name, bool ok) { std::cout << "T " << name << '
    '(ok ? "=ok" : "=FAIL") << std::endl; }'
)


class Case:
    def __init__(self, suite, name, code):
        self.suite = suite
        self.manual = name.startswith("@manual ")
        self.fails = name.startswith("@fails ")
        self.only_mac = name.startswith("@mac ")
        self.not_mac = name.startswith("@notmac ")
        self.only_linux = name.startswith("@linux ")
        self.name = (name.removeprefix("@manual ").removeprefix("@fails ")
                     .removeprefix("@mac ").removeprefix("@notmac ").removeprefix("@linux "))
        self.code = code.replace("{ROOT}", ROOT.as_posix())
        self.expects = f'T("{self.name}"' in self.code

    def applies(self):
        """False for a case written for another platform."""
        on_mac = sys.platform == "darwin"
        on_linux = sys.platform.startswith("linux")
        return (not (self.only_mac and not on_mac) and not (self.not_mac and on_mac)
                and not (self.only_linux and not on_linux))


def load_suite(path):
    """One block per line as name|code. Blank lines and lines starting // are skipped."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        name, code = line.split("|", 1)
        cases.append(Case(path.stem, name.strip(), code.strip()))
    return cases


class Host:
    """A running host application with a live session on a TCP port."""

    def __init__(self, executable, port):
        self.port = port
        self.log = tempfile.NamedTemporaryFile(prefix="mf_live_", suffix=".log", delete=False)
        env = dict(os.environ, MF_LIVE_PORT=str(port))
        env.pop("MF_LIVE_MATRIX", None)
        self.process = subprocess.Popen(
            [str(executable)], cwd=executable.parent, env=env,
            stdout=self.log, stderr=subprocess.STDOUT)
        self.socket = self._connect()
        self.send(PRELUDE)

    def _connect(self, timeout=180):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            try:
                return socket.create_connection(("127.0.0.1", self.port), timeout=120)
            except OSError:
                time.sleep(0.5)
        self.process.kill()
        self.process.wait()
        raise SystemExit(f"the host never listened on port {self.port}, see {self.log.name}")

    def send(self, code):
        """Returns the reply: empty on success, None if the host is gone."""
        try:
            self.socket.sendall(code.encode() + b"\n")
            reply = self.socket.recv(65536)
        except OSError:
            return None
        return reply.decode(errors="replace").strip() if reply else None

    def output(self):
        return Path(self.log.name).read_text(encoding="utf-8", errors="replace")

    def run(self, case):
        """None on success, otherwise why it failed."""
        before = len(self.output())
        reply = self.send(case.code)
        time.sleep(0.2)
        added = self.output()[before:]
        if reply == "" and case.expects:
            deadline = time.monotonic() + 5
            while f"T {case.name}=ok" not in added and time.monotonic() < deadline:
                time.sleep(0.2)
                added = self.output()[before:]
        missing = [line for line in added.splitlines()
                   if "Symbols not found" in line or ": error:" in line]
        detail = (" | " + missing[0].strip()[:200]) if missing else ""

        if reply is None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                return "no reply" + detail
            return f"host died with {self.process.returncode & 0xFFFFFFFF:#010x}" + detail
        if case.fails:
            return None if reply else "was meant to fail, and succeeded"
        if reply:
            return reply[:160] + detail
        if case.expects and f"T {case.name}=ok" not in added:
            return "ran, but did not report ok" + detail
        return None

    def close(self):
        """Ask the application to exit and return its exit code."""
        if self.process.poll() is None:
            self.send("MayaFlux::Unblock();")
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                return None
        return self.process.returncode & 0xFFFFFFFF


def find_executable(project):
    name = project.name + (".exe" if sys.platform == "win32" else "")
    for candidate in (project / "build" / name,):
        if candidate.exists():
            return candidate
    raise SystemExit(f"no {name} under {project / 'build'}; run with --build")


def setup(project):
    """Put the harness host sources into a Weave project, keeping what was there."""
    source = project / "src"
    if not source.is_dir():
        raise SystemExit(f"{project} is not a project: create one with 'Weave new <name> --with-lila'")
    existing = source / "user_project.hpp"
    backup = source / "user_project.hpp.orig"
    if existing.exists() and not backup.exists():
        shutil.copy(existing, backup)
        print(f"kept your user_project.hpp as {backup.name}")
    for name in HOST_FILES:
        shutil.copy(HERE / "host" / name, source / name)


def build(project):
    subprocess.run(["cmake", "--preset", "release"], cwd=project, check=True)
    subprocess.run(["cmake", "--build", "--preset", "release"], cwd=project, check=True)


def run_cases(executable, cases, port):
    """One session for all of them, a new one after a crash."""
    failures = []
    host = None
    exit_codes = []
    for case in cases:
        if host is None:
            host = Host(executable, port)
        reason = host.run(case)
        print(f"  {'ok  ' if reason is None else 'FAIL'} {case.suite}/{case.name}"
              + ("" if reason is None else f": {reason}"), flush=True)
        if reason is not None:
            failures.append((case, reason))
        if host.process.poll() is not None:
            host = None
            port += 1
    if host:
        exit_codes.append(host.close())
    return failures, exit_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, required=True, help="a Weave project made --with-lila")
    parser.add_argument("--setup", action="store_true", help="copy the harness host sources into the project")
    parser.add_argument("--build", action="store_true", help="configure and build the project")
    parser.add_argument("--suite", action="append", help="suite name under suites/, repeatable; default all")
    parser.add_argument("--only", action="append", help="case name, repeatable")
    parser.add_argument("--manual", action="store_true", help="include cases that need you at the screen")
    parser.add_argument("--run", action="store_true", help="run every suite after --setup or --build")
    parser.add_argument("--matrix", action="store_true", help="run the type matrix only")
    parser.add_argument("--port", type=int, default=9137)
    options = parser.parse_args()
    project = options.project.expanduser().resolve()

    if options.setup:
        setup(project)
    if options.build:
        build(project)
    if (options.setup or options.build) and not (options.matrix or options.suite or options.only or options.run):
        return 0
    executable = find_executable(project)

    if options.matrix:
        env = dict(os.environ, MF_LIVE_MATRIX="1")
        done = subprocess.run([str(executable)], cwd=executable.parent, env=env,
                              capture_output=True, text=True, errors="replace", timeout=600)
        lines = [line for line in done.stdout.splitlines() if line.startswith(("JIT ", "HOST ", "MATRIX"))]
        bad = [line for line in lines if not line.endswith("=ok") and line != "MATRIX done"]
        print(f"matrix: {sum(line.endswith('=ok') for line in lines)} ok, {len(bad)} not ok, "
              f"exit {done.returncode & 0xFFFFFFFF:#010x}")
        print("\n".join(bad))
        return 1 if bad or done.returncode or "MATRIX done" not in lines else 0

    names = options.suite or sorted(path.stem for path in (HERE / "suites").glob("*.txt"))
    cases = [case for name in names for case in load_suite(HERE / "suites" / f"{name}.txt")]
    if options.only:
        cases = [case for case in cases if case.name in options.only]
    cases = [case for case in cases if case.applies()]
    if not options.manual:
        cases = [case for case in cases if not case.manual]

    print(f"{len(cases)} cases, shared session per suite")
    failures, exit_codes = [], []
    for index, name in enumerate(names):
        chosen = [case for case in cases if case.suite == name]
        if chosen:
            found, codes = run_cases(executable, chosen, options.port + index * 100)
            failures += found
            exit_codes += codes

    real = []
    if failures:
        print("\nrerunning each failure alone, after the cases it depends on")
        for offset, (case, _) in enumerate(failures):
            needed = [other for other in cases if other.suite == case.suite and other.name.startswith("setup_")]
            host = Host(executable, options.port + 1000 + offset)
            for other in needed:
                host.run(other)
            reason = host.run(case)
            host.close()
            if reason is None:
                print(f"  knock-on {case.suite}/{case.name}: passes alone")
            else:
                real.append(case)
                print(f"  REAL     {case.suite}/{case.name}: {reason}")

    print(f"\n{len(cases) - len(failures)} passed, {len(real)} failed alone, "
          f"{len(failures) - len(real)} failed only after earlier cases")
    print("exit codes: " + ", ".join("timeout" if code is None else f"{code:#010x}" for code in exit_codes))
    return 1 if failures or any(code != 0 for code in exit_codes) else 0


if __name__ == "__main__":
    sys.exit(main())
