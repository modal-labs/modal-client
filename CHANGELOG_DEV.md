# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Volume downloads apply `MODAL_VOLUME_BLOCK_READ_TIMEOUT` to socket connection setup as well as read inactivity, and randomize the delay between block retries.
- `modal shell <image-id>` starts a PowerShell session when the Image runs Windows Server. `--add-local`, `--cloud`, and `--gpu` are not supported with such an Image.
- The client now retries transient gRPC failures up to five times by default, with randomized delays capped at three seconds.
- Added `ContainerProcess.terminate()` to stop an individual exec.

## JS

- Added `Volume.iterDir()` and `Volume.listDir()` to list the files in a Volume.
- Added `Volume.removeFile()` to remove a file or directory from a Volume.
- Added `ContainerProcess.terminate()` to stop an individual exec.

## Go

- Added `Volume.IterDir()` and `Volume.ListDir()` to list the files in a Volume.
- Added `Volume.RemoveFile()` to remove a file or directory from a Volume.
- Added `ContainerProcess.Terminate()` to stop an individual exec.
