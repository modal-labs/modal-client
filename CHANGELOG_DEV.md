# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Volume downloads apply `MODAL_VOLUME_BLOCK_READ_TIMEOUT` to socket connection setup as well as read inactivity, and randomize the delay between block retries.
- `modal shell <image-id>` starts a PowerShell session when the Image runs Windows Server. `--add-local`, `--cloud`, and `--gpu` are not supported with such an Image.
- The client now retries transient gRPC failures up to five times by default, with randomized delays capped at three seconds.

## JS

- Added `Sandbox.events.fetch()` and `Sandbox.events.tail()` to inspect exec, TCP, and HTTP activity in a Sandbox.
- Adds `tell()` and `seek()` to Sandbox.exec stdout and stderr readers to get and set the current byte offset of the reader
- Reattach to a process started with `Sandbox.exec()` using `sandbox.processes.get(processId)`, where `processId` is the identifier returned by `execProcess.processId`.
- Add trusted CA certificates via `MODAL_EXTRA_CA_CERT_FILE` or `MODAL_EXTRA_CA_CERT_DIR`, or in a `.modal.toml` profile.
- Use `encryptionKey` when creating or mounting a directory snapshot with a customer-supplied key on a Sandbox or Sidecar. The old `experimentalEncryptionKey` option is deprecated.
- `Sandbox.setTags()` fails on a terminated Sandbox; any existing tags can still be read with `getTags()`.
- `OutboundRoute.https` header replacements now accept Secrets from `client.secrets.fromObject`, as well as named ones. Their values are sent with the outbound policy and aren't stored, and the Sandbox's code still can't read them. `client.secrets.fromObject` Secrets aren't supported by persistent Sandboxes or Sandboxes with a GPU, or when the `sandbox_v2` setting is turned off.
- `client.sandboxes.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
- Added `Sandbox.status()`, which returns a `SandboxStatus` snapshot of the Sandbox's lifecycle: its state (`SandboxState`), why it terminated (`SandboxTerminationReason`), its exit code, and the `isRunning` and `terminatedWithError` predicates. It also works on a detached Sandbox.

- Added OIDC identity token authentication. Set `MODAL_OIDC_TOKEN_FILE` and `MODAL_OIDC_TRUST_ID`, and the SDK exchanges the token for an access token and renews it automatically.
- Added access token authentication with `MODAL_ACCESS_TOKEN` and the `accessToken` option of `ModalClient`. The SDK sends the token as-is and doesn't renew it.

## Go

- Added `Sandbox.Events.Fetch()` and `Sandbox.Events.Tail()` to inspect exec, TCP, and HTTP activity in a Sandbox.
- Adds `Tell()` and `Seek()` to Sandbox.Exec stdout and stderr readers to get and set the current byte offset of the reader
- Reattach to a process started with `Sandbox.Exec()` using `sandbox.Processes.Get()` with the process ID returned by `execProcess.ProcessID()`.
- Add trusted CA certificates via `MODAL_EXTRA_CA_CERT_FILE` or `MODAL_EXTRA_CA_CERT_DIR`, or in a `.modal.toml` profile.
- Use `EncryptionKey` when creating or mounting a directory snapshot with a customer-supplied key on a Sandbox or Sidecar. The old `ExperimentalEncryptionKey` field is deprecated.
- `Sandbox.SetTags()` fails on a terminated Sandbox; any existing tags can still be read with `GetTags()`. `SetTags()` also returns `InvalidError` for invalid tags.
- `OutboundRouteHTTPS` header replacements now accept Secrets from `Client.Secrets.FromMap`, as well as named ones. Their values are sent with the outbound policy and aren't stored, and the Sandbox's code still can't read them. `Client.Secrets.FromMap` Secrets aren't supported by persistent Sandboxes or Sandboxes with a GPU, or when the `sandbox_v2` setting is turned off.
- `Sandboxes.Create()`, `Sandbox.Exec()`, and `Sandbox.Filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
- Added `Sandbox.Status()`, which returns a `SandboxStatus` snapshot of the Sandbox's lifecycle: its state (`SandboxState`), why it terminated (`SandboxTerminationReason`), its exit code, and the `IsRunning` and `TerminatedWithError` predicates. It also works on a detached Sandbox.
- Added OIDC identity token authentication. Set `MODAL_OIDC_TOKEN_FILE` and `MODAL_OIDC_TRUST_ID`, and the SDK exchanges the token for an access token and renews it automatically.
- Added access token authentication with `MODAL_ACCESS_TOKEN` and the `AccessToken` field of `ClientParams`. The SDK sends the token as-is and doesn't renew it.
