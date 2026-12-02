# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- `modal environment roles update --role` and `Environment.roles.update()` now accept the name of a custom role defined in the Workspace, in addition to `contributor`, `viewer` and `no-access`.
- Fixed excessive client memory use when passing large arguments to a Function. Large arguments are uploaded in parts, and each part held its own full copy of the argument, so a 500 MiB argument used about 5 GB of extra memory and multi-GB arguments could exhaust memory. Parts now share one copy of the data.
- `Sandbox.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.

## JS

- `client.sandboxes.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.

## Go

- `Sandboxes.Create()`, `Sandbox.Exec()`, and `Sandbox.Filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
