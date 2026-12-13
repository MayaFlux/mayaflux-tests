# Live code harness

Checks what works when C++ is typed into a running Host application. It is not part of the CTest binaries: it needs an
application built by Weave against an installed MayaFlux.

## Run

```sh
Weave new LiveCheck ~/MayaFluxChecks --with-lila
python tests/live/run_live.py --project ~/MayaFluxChecks/LiveCheck --setup --build
python tests/live/run_live.py --project ~/MayaFluxChecks/LiveCheck            # every suite
python tests/live/run_live.py --project ~/MayaFluxChecks/LiveCheck --suite cpp
python tests/live/run_live.py --project ~/MayaFluxChecks/LiveCheck --matrix   # types both ways, then a session stop and restart
python tests/live/run_live.py --project ~/MayaFluxChecks/LiveCheck --manual --only audio_from_picker
```

`--setup` copies `host/` into the project's `src/`, keeping your `user_project.hpp` as `user_project.hpp.orig`.
A failed case is run again in a fresh session, which separates a real failure from one caused by an earlier block.
The `media` suite opens windows and makes a quiet tone.

## Install, check and remove a local install

```sh
python tests/live/local_install.py check                       # what conflicts with this platform's prefix
sudo python tests/live/local_install.py install --clean        # an elevated shell on Windows, no sudo on macOS
python tests/live/local_install.py uninstall                   # dry run, lists counts
sudo python tests/live/local_install.py uninstall --apply
```

The prefix is `/usr/local` on Linux, `/opt/homebrew` on macOS (the runtime paths compiled into the library) and
`C:/MayaFlux` on Windows. `--build` names another tree, `--prefix` another prefix and `--config` the configuration of a
multi config generator. `install` and `check` report what would conflict: on Linux a copy under `/usr`, which CMake and the
loader find first, on macOS the Homebrew package, and on every platform a `share/MayaFlux/.version` that this tree's manifest
does not list. `install` stops on a conflict unless `--force` is given, and `--clean` first removes this tree's earlier
install so nothing stale is left. `uninstall` removes the files recorded in the tree's `install_manifest.txt`, inside the
prefix and nowhere else, then empty directories named `MayaFlux`. Files an earlier install left that the latest manifest does
not list are reported, not removed.

## Paste blocks by hand

Every line of `suites/*.txt` is `name|block`. Paste the block into any client of a running session. Replace `{ROOT}`
with the MayaFlux source path. Blocks that call `T(...)` need this first:

```cpp
void T(const char* name, bool ok) { std::cout << "T " << name << (ok ? "=ok" : "=FAIL") << std::endl; }
```

An empty reply means the block ran. `lila.ps1` on Windows and `nc -U <socket>` elsewhere both work; the host logs the
socket path as it starts.

## Add a case

One line in a suite. Prefixes: `setup_` is run again before a case is retried alone, `@fails ` expects an error reply,
`@manual ` needs you at the screen, `@mac ` runs only on macOS, `@notmac ` everywhere else and `@linux ` only on Linux. On macOS a block runs on the
main thread, so one that must wait for the render loop reports from a detached thread instead of sleeping. For a type that should cross between host and live code, add it to
`host/live_matrix.hpp`, and its declaration to `host/live_types.hpp`.
