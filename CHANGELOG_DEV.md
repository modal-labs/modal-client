# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Adds `tell()` and `seek()` to Sandbox.exec stdout and stderr readers to get and set the current byte offset of the reader
- It's now possible to reattach to a previously started `Sandbox.exec()` using `sandbox.processes.get(process_id)`, where process_id is the identifier returned by `exec_process.object_id`.
- The Python SDK and Modal CLI support additional CA certificates via `MODAL_EXTRA_CA_CERT_FILE` or `MODAL_EXTRA_CA_CERT_DIR`, and through the corresponding `.modal.toml` settings.
- `modal shell` and Sandbox commands such as `Sandbox.exec()` now verify certificates using the same trusted CAs as the rest of the client, including any added with `MODAL_EXTRA_CA_CERT_FILE` or `MODAL_EXTRA_CA_CERT_DIR`. They previously used the system CA store.
- `modal server deploy` accepts `--compute-region` to restrict the regions where the Server's containers can run, and `--routing-region` as the name of the option for the region that requests are routed through. `--region` still works as an alias of `--routing-region`.
- Use `encryption_key` when creating or mounting a directory snapshot with a customer-supplied key on a Sandbox or Sidecar. The old `_experimental_encryption_key` argument still works but emits a deprecation warning.
- Added `Sandbox.events.fetch()` and `Sandbox.events.tail()` to inspect exec, TCP, and HTTP activity in a Sandbox.
- The SDK now issues a warning when a connection to Modal negotiates a TLS version older than 1.3. Modal recommends TLS 1.3 or newer. Connections fall back to an older version when Python is linked against an OpenSSL build without TLS 1.3 support, or when a network proxy that inspects TLS traffic doesn't support TLS 1.3.
- The SDK now issues a warning when a connection to Modal negotiates the X25519 or P-256 key exchange group. Modal recommends the `X25519MLKEM768` hybrid post-quantum group, which is available when Python is linked against OpenSSL 3.5 or newer. The check needs Python 3.15 or newer, since older Python versions can't report the negotiated group.
- `Sandbox.set_tags()` raises `ConflictError` on a terminated Sandbox; any existing tags can still be read with `get_tags()`.
- When a Function restores from a memory snapshot, it unsets keys removed from an attached Secret if their environment variables still hold the original Secret values. It preserves values the application changed.
- `modal endpoint library` displays video input support and accepts `--input-modality video`.
- `OutboundRoute.https` header replacements now accept Secrets from `Secret.from_dict`, as well as named ones. Their values are sent with the outbound policy and aren't stored, and the Sandbox's code still can't read them. `Secret.from_dict` Secrets aren't supported by persistent Sandboxes or Sandboxes with a GPU or PTY, or when the `sandbox_v2` setting is turned off.
- Fixed large file uploads (e.g. `modal volume put`) failing with `Error when completing multipart upload: 503` when the storage provider throttles the request that finalizes a multipart upload. That request is now retried with backoff on transient errors.
- The Modal SDK no longer depends on the `toml` package. The `.modal.toml` config file and `pyproject.toml` files are now parsed with the standard library's `tomllib`, which strictly follows the TOML 1.0 spec. Commands that update `.modal.toml` (such as `modal token set` and `modal profile activate`) now raise an error, leaving the file unchanged, if it contains values other than strings, booleans, 64-bit integers, and floats (other than NaN), such as arrays, dates, or nested tables.
- `modal environment roles update --role` and `Environment.roles.update()` now accept the name of a custom role defined in the Workspace, in addition to `contributor`, `viewer` and `no-access`.
- Fixed `.dockerignore` exceptions written with a leading slash, such as `!/keep.txt`, being ignored. Matching files are now included in the build context of `Image.from_dockerfile()` and `Image.dockerfile_commands()`, as with Docker. This also applies to `FilePatternMatcher`.
- Fixed excessive client memory use when passing large arguments to a Function. Large arguments are uploaded in parts, and each part held its own full copy of the argument, so a 500 MiB argument used about 5 GB of extra memory and multi-GB arguments could exhaust memory. Parts now share one copy of the data.
- `Sandbox.create()`, `Sandbox.exec()`, and `Sandbox.filesystem` accept absolute drive-letter paths such as `C:\work` and `D:/work`.
- `Sandbox.mount_image()`, `Sandbox.unmount_image()`, and `Sandbox.snapshot_directory()` accept drive-letter paths such as `C:\data` and `E:`.
- `modal shell --platform windows/amd64` starts a PowerShell session in a new Windows Server Sandbox, using the `modal/base/windows-server:latest` Image. `--cmd` runs its command with `powershell.exe -Command`; `--image`, `--add-python`, `--add-local`, `--cloud`, and `--gpu` are not supported.
- Fixed `modal.Retries(max_delay=...)` not capping the delay between retries that the client schedules, such as retries of `.map()` inputs. Delays could previously grow past `max_delay` with each retry.
- Fixed `Sandbox.exec()` and other Sandbox operations failing behind proxies that rely on ALPN to select HTTP/2, such as TLS-inspecting proxies. The connection to a Sandbox now offers HTTP/2 during the TLS handshake.
- Added `Sandbox.status()`, which returns a `modal.types.SandboxStatus` snapshot of the Sandbox's lifecycle: its state (`SandboxState`), why it terminated (`SandboxTerminationReason`), its exit code, and the `is_running` and `terminated_with_error` predicates. It also works on a detached Sandbox.
- Fixed `modal volume get` writing every file to a single local path when downloading a directory to a `LOCAL_DESTINATION` that does not exist. The destination is now created as a directory holding the remote directory's contents, so `modal volume get vol outputs results` produces `results/a.txt`, `results/b.txt`, and so on (an empty remote directory produces an empty `results/`). Downloading into an existing directory is unchanged and places the remote directory inside it, at `results/outputs/...`, so running the same command a second time nests the download rather than replacing the first one.
  - A remote directory is always downloaded as a directory, even when it contains a single file: `modal volume get vol outputs model.bin`, where `outputs` holds only `model.bin`, now creates `model.bin/model.bin` rather than a file. To download a single file, pass its path, e.g. `modal volume get vol outputs/model.bin model.bin`.
  - A Volume file or directory name that becomes part of the local path must now be a valid local file name; otherwise the download fails with a usage error rather than writing outside of `LOCAL_DESTINATION` or to a different file than the one named. On Windows this rejects names containing reserved characters such as `\` or `:`, device names such as `NUL` or `aux.py`, and names ending in a space or period. A `REMOTE_PATH` containing `..` is rejected for the same reason.
- Added OIDC identity token authentication. Set `MODAL_OIDC_TOKEN_FILE` and `MODAL_OIDC_TRUST_ID`, and the SDK exchanges the token for an access token and renews it automatically.
- Added access token authentication with `MODAL_ACCESS_TOKEN` and `Client.from_access_token()`. The SDK sends the token as-is and doesn't renew it.
- `modal server deploy` accepts `--proxy` to send the Server's outbound traffic through a Modal Proxy, and `--nonpreemptible` to run its containers on nonpreemptible instances.

## JS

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
