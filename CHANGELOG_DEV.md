# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Volume downloads apply `MODAL_VOLUME_BLOCK_READ_TIMEOUT` to socket connection setup as well as read inactivity, and randomize the delay between block retries.
- `modal shell <image-id>` starts a PowerShell session when the Image runs Windows Server. `--add-local`, `--cloud`, and `--gpu` are not supported with such an Image.
- The client now retries transient gRPC failures up to five times by default, with randomized delays capped at three seconds.
- Added `ContainerProcess.terminate()` to stop an individual exec.
- `Secret.info()` now includes the Secret's `keys`. Pass `refresh=True` to fetch the current keys from the server.
- Added `modal secret info` to show a Secret's keys, creation details, and last usage time. Secret values are not shown.
- Deprecated generator Functions. Defining a Function or method that `yield`s with `@app.function`, `@modal.method` or `is_generator=True`, and calling `.remote_gen()`, now issue a deprecation warning. Generator Functions keep working and will be removed in a future release (targeted for January 2028). Use Modal Servers (`@app.server()`) for HTTP streaming, or `.spawn()` with `modal.Queue` for asynchronous background Functions. See https://modal.com/docs/guide/migrate-generators.

## JS

- Added `Volume.iterDir()` and `Volume.listDir()` to list the files in a Volume.
- Added `Volume.removeFile()` to remove a file or directory from a Volume.
- Added `ContainerProcess.terminate()` to stop an individual exec.

## Go

- Added `Volume.IterDir()` and `Volume.ListDir()` to list the files in a Volume.
- Added `Volume.RemoveFile()` to remove a file or directory from a Volume.
- Added `ContainerProcess.Terminate()` to stop an individual exec.
