# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Fixed large file uploads (e.g. `modal volume put`) failing with `Error when completing multipart upload: 503` when the storage provider throttles the request that finalizes a multipart upload. That request is now retried with backoff on transient errors.
- The Modal SDK no longer depends on the `toml` package. The `.modal.toml` config file and `pyproject.toml` files are now parsed with the standard library's `tomllib`, which strictly follows the TOML 1.0 spec. Commands that update `.modal.toml` (such as `modal token set` and `modal profile activate`) now raise an error, leaving the file unchanged, if it contains values other than strings, booleans, 64-bit integers, and floats (other than NaN), such as arrays, dates, or nested tables.
- `modal environment roles update --role` and `Environment.roles.update()` now accept the name of a custom role defined in the Workspace, in addition to `contributor`, `viewer` and `no-access`.
- Fixed `.dockerignore` exceptions written with a leading slash, such as `!/keep.txt`, being ignored. Matching files are now included in the build context of `Image.from_dockerfile()` and `Image.dockerfile_commands()`, as with Docker. This also applies to `FilePatternMatcher`.
- Fixed excessive client memory use when passing large arguments to a Function. Large arguments are uploaded in parts, and each part held its own full copy of the argument, so a 500 MiB argument used about 5 GB of extra memory and multi-GB arguments could exhaust memory. Parts now share one copy of the data.
- `Sandbox.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
- Fixed `modal.Retries(max_delay=...)` not capping the delay between retries that the client schedules, such as retries of `.map()` inputs. Delays could previously grow past `max_delay` with each retry.

## JS

- `client.sandboxes.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.

## Go

- `Sandboxes.Create()`, `Sandbox.Exec()`, and `Sandbox.Filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
