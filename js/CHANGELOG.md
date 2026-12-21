# JS SDK Release Notes

## Latest

### 0.12.1 (2026-12-21)

Sandboxes are now easier to observe and reconnect to:

- The [`Sandbox.status()`](/docs/sdk/js/latest/Sandbox#status) method returns a [`SandboxStatus`](/docs/sdk/js/latest/SandboxStatus) snapshot of the Sandbox's lifecycle: its state, why it terminated, its exit code, and the `isRunning` and `terminatedWithError` fields. It also works on detached Sandboxes.
- The [`Sandbox.events`](/docs/sdk/js/latest/Sandbox#sandboxevents) namespace fetches (by time range) or tails exec, TCP, and HTTP activity inside a Sandbox.
- You can reattach to a process started with [`Sandbox.exec()`](/docs/sdk/js/latest/Sandbox#exec) by passing the ID from [`ContainerProcess.processId`](/docs/sdk/js/latest/ContainerProcess) to [`Sandbox.processes.get()`](/docs/sdk/js/latest/Sandbox#processesget). Use tell() and seek() on its stdout and stderr readers to read or set their byte offset to resume reading where you left off.

There are two new ways to authenticate the SDK without a long-lived Modal token:

- OIDC identity token: set `MODAL_OIDC_TOKEN_FILE` and `MODAL_OIDC_TRUST_ID`. The SDK exchanges the token for an access token and renews it automatically.
- Access token: set `MODAL_ACCESS_TOKEN` or pass the `accessToken` option to the [`ModalClient`](/docs/sdk/js/latest/ModalClient#constructor) constructor. The token is sent as-is and is not renewed.

Other enhancements:

- Trusted CA certificates can now be added with the `MODAL_EXTRA_CA_CERT_FILE` or `MODAL_EXTRA_CA_CERT_DIR` environment variables, or in a `.modal.toml` profile.
- [`client.sandboxes.create()`](/docs/sdk/js/latest/Sandbox#create), [`Sandbox.exec()`](/docs/sdk/js/latest/Sandbox#exec), and [`Sandbox.filesystem`](/docs/sdk/js/latest/Sandbox#sandboxfilesystem) now accept absolute Windows drive-letter paths such as `C:\work` and `D:/work`.
- `encryptionKey` is now the option for creating ([`snapshotDirectory()`](/docs/sdk/js/latest/Sandbox#snapshotdirectory)) or mounting ([`mountImage()`](/docs/sdk/js/latest/Sandbox#mountimage)) a directory snapshot with a customer-supplied key on a Sandbox or Sidecar. `experimentalEncryptionKey` is deprecated.
- [`Sandbox.setTags()`](/docs/sdk/js/latest/Sandbox#settags) fails on a terminated Sandbox; any existing tags can still be read with [`getTags()`](/docs/sdk/js/latest/Sandbox#gettags). `setTags()` also throws [`InvalidError`](/docs/sdk/js/latest/Errors#invaliderror) for invalid tags.
- [`OutboundRoute.https()`](/docs/sdk/js/latest/OutboundRoute#https) header replacements now accept Secrets from [`client.secrets.fromObject()`](/docs/sdk/js/latest/Secret#fromobject), as well as named ones. Their values are sent with the outbound policy and aren't stored, and the Sandbox's code still can't read them. These Secrets aren’t supported on persistent Sandboxes, GPU or PTY Sandboxes.

### 0.12.0 (2026-12-01)

- Sandboxes now support fine-grained [control over network egress](/docs/guide/sandbox-networking#outbound-access-control) via [`OutboundPolicy`](/docs/sdk/js/latest/OutboundPolicy) and [`OutboundRoute`](/docs/sdk/js/latest/OutboundRoute) objects:
  - Pass an Outbound Policy to [`client.sandboxes.create()`](/docs/sdk/js/latest/Sandbox#create) with the `outboundPolicy` option (or update it on a running Sandbox with [`Sandbox.setOutboundPolicy()`](/docs/sdk/js/latest/Sandbox#setoutboundpolicy)) to precisely specify an allowlist of CIDRs or domains that requests from inside the Sandbox can reach.
  - The Outbound Policy also supports [Secret Injection](/docs/guide/outbound-policies#secret-injection) via header replacement in outbound HTTPS requests. This allows you to withhold sensitive API credentials from untrusted processes in the Sandbox.
  - DNS lookups from the Sandbox are [filtered](/docs/guide/outbound-policies#dns-lookups) to the domains in its routes when the policy ends by blocking unmatched traffic.
  - These new APIs replace the existing `outboundCidrAllowlist` and `outboundDomainAllowlist` options of `client.sandboxes.create()` and the [`Sandbox.updateNetworkPolicy()`](/docs/sdk/js/latest/Sandbox#updatenetworkpolicy) method, along with the `experimentalOutboundPolicy` option, the [`ExperimentalOutboundPolicy`](/docs/sdk/js/latest/ExperimentalOutboundPolicy) object, and the `Sandbox.experimentalUpdateOutboundPolicy()` method, all of which are now deprecated.
- Modal compute can now target ARM processors by passing `platform: "linux/arm64"` to [`client.images.fromRegistry()`](/docs/sdk/js/latest/Image#fromregistry). Images still default to the `linux/amd64` [platform](/docs/guide/images#choose-the-image-platform) when not specified.
- The [`client.images.fromRegistry()`](/docs/sdk/js/latest/Image#fromregistry) method can now pull from AWS ECR or GCP Artifact Registry, selecting the registry authentication type based on the keys of the provided [`Secret`](/docs/sdk/js/latest/Secret), matching the behavior of the Python SDK.
- The `gpu` option of [`client.sandboxes.create()`](/docs/sdk/js/latest/Sandbox#create) now accepts a list of GPU types in order of preference, e.g. `gpu: ["H100", "A100-80GB"]`, allowing Sandbox creation to [fall back](/docs/guide/gpu#gpu-fallbacks) instead of queueing when preferred capacity is unavailable.

This release also includes a small number of breaking changes:

- Legacy [Image Builder Versions](/docs/guide/images#image-builder-updates) (2024.10 or earlier) are no longer supported, so you must set a compatible Image Builder Version at the [Workspace](/settings/image-builder-version) or [Environment](/settings/workspace-management/environments/all) level to build Images. Images that were already built with a legacy version can still be used via [`client.images.fromId()`](/docs/sdk/js/latest/Image#fromid) or [`client.images.fromName()`](/docs/sdk/js/latest/Image#fromname). See the [migration guides](/docs/guide/migrate-image-builder) for details on updating.
- The `sub` claim of a Sandbox's [OIDC identity token](/docs/guide/oidc-integration) (`MODAL_IDENTITY_TOKEN`, and the token a [`CloudBucketMount`](/docs/sdk/js/latest/CloudBucketMount) uses to assume a role) now identifies the Sandbox by name instead of by ID, so a trust policy can be written before the Sandbox exists.

## 0.11

### 0.11.2 (2026-11-16)

- The new [`App.stats()`](/docs/sdk/js/latest/App#stats) method reports high-level Function, Server, and Sandbox stats for an App.
- It's also possible to query Sandbox-specific stats, including costs, via the new [`App.sandboxes.stats()`](/docs/sdk/js/latest/App#appsandboxes) method. This method supports flexible aggregation based on Sandbox tags.
- Apps can now be programmatically stopped using the new [`App.stop()`](/docs/sdk/js/latest/App#stop) method.
- The new [`Function_.info()`](/docs/sdk/js/latest/Function#info) method reports basic information about a Function.
- The new [`client.environments.fromContext()`](/docs/sdk/js/latest/Environment#fromcontext) method looks up the Environment defined by the local configuration, or the server's default Environment.
- The [`Sandbox.waitUntilReady()`](/docs/sdk/js/latest/Sandbox#waituntilready) method now works without a readiness probe, resolving when the Sandbox has started.
- The [`Image.build()`](/docs/sdk/js/latest/Image#build) method now throws a [`NotFoundError`](/docs/sdk/js/latest/Errors#notfounderror) instead of a raw gRPC error when building on top of an Image that doesn't exist.
- Sandboxes no longer set the `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `BLIS_NUM_THREADS`, `ORT_INTRA_OP_NUM_THREADS`, and `ORT_INTER_OP_NUM_THREADS` environment variables by default. Inside the Sandbox, the visible CPU count will correspond to the CPU limit.

### 0.11.1 (2026-10-15)

This release introduces a number of tools for programmatic observability.

- The new [`Function_.stats()`](/docs/sdk/js/latest/Function#stats) method retrieves aggregate Function performance and resource statistics over a time range.
- The new [`Function_.metrics`](/docs/sdk/js/latest/Function#functionmetrics) surface provides a flexible query interface for fetching detailed time-resolved data about performance and resource consumption.
- The new [`App.info()`](/docs/sdk/js/latest/App#info) method reports basic information about the lifecycle and members of an App.
- It's now possible to look up and manage Environments in code:
  - Use the new [`client.environments.fromName()`](/docs/sdk/js/latest/Environment#fromname) method to look up an Environment.
  - Use methods in the new [`client.environments.objects`](/docs/sdk/js/latest/Environment#modalenvironmentsobjects) namespace to create, list, and delete Environments.
  - Use the new [`environment.apps.list()`](/docs/sdk/js/latest/Environment#environmentapps) method to iterate over the Apps in an Environment.
- The new [`client.functions.fromId()`](/docs/sdk/js/latest/Function#fromid) method looks up a Function by its ID.
- The [`client.volumes.fromName()`](/docs/sdk/js/latest/Volume#fromname) method now accepts a `version` parameter, supporting [v2 Volumes](/docs/guide/volumes#volumes-v2).
- The [`client.sandboxes.fromName()`](/docs/sdk/js/latest/Sandbox#fromname) method will now return the most recently-terminated Sandbox that used the name (if it has not been claimed since) with `includeTerminated: true`.
- Writes through the [`Sandbox.filesystem`](/docs/sdk/js/latest/Sandbox#sandboxfilesystem) methods are now even more performant.
- The [`FunctionCall.get()`](/docs/sdk/js/latest/FunctionCall#get) method now throws a [`TimeoutError`](/docs/sdk/js/latest/Errors#timeouterror) when `timeoutMs` elapses before the Function finishes, so that it can be distinguished from the Function call exceeding its own execution timeout ([`FunctionTimeoutError`](/docs/sdk/js/latest/Errors#functiontimeouterror)):
  - For backward compatibility, the error still matches `instanceof FunctionTimeoutError`, but doing so logs a deprecation warning and will stop working in a future release. Check `instanceof TimeoutError` first instead.
  - Checking `err.name === "FunctionTimeoutError"` no longer matches this case, since `err.name` is now `"TimeoutError"`.

### 0.11.0 (2026-09-28)

- Sandboxes now use our [next-generation backend](/blog/scaling-to-1-million-concurrent-sandboxes-in-seconds), affording substantially higher creation rates and concurrency limits for CPU Sandboxes. No code changes are required, but there are some semantic differences to be aware of:
  - The [`Sandbox.create()`](/docs/sdk/js/latest/Sandbox#create) method now blocks until the Sandbox is scheduled instead of returning immediately.
  - If a Sandbox is unable to be scheduled (e.g. due to unsatisfiable resource or placement requests), creation will time out and raise a [`ResourceExhaustedError`](/docs/sdk/js/latest/Errors#resourceexhaustederror.).
- Sandboxes can now use a full virtual machine as the runtime, providing better support for workflows like running Docker:
  - Set `runtime: "vm"` in the params for [`Sandbox.create()`](/docs/sdk/js/latest/Sandbox#create) to enable.
  - To force continued use of the gVisor runtime, set `runtime="gvisor"`. This is the current default behavior, but the default may change in the future.
- We've added a [`Sandbox.logs`](/docs/sdk/js/latest/Sandbox#sandboxlogs) namespace with methods for fetching logs from the entrypoint process of a Sandbox.

## 0.10

### 0.10.1 (2026-09-10)

- It's now possible to opt into a [more performant Sandbox backend](/blog/scaling-to-1-million-concurrent-sandboxes-in-seconds) by setting a `MODAL_SANDBOX_V2=1` environment variable or a `sandbox_v2 = true` profile configuration in `.modal.toml`. Sandboxes will then use the new backend without any code changes. This will become the default behavior in an upcoming release; setting the flag lets you opt in early.
- The client now releases the connection to a Sandbox host when the connection is idle and automatically reconnects on subsequent operations, so it is no longer necessary to call [`Sandbox.detach()`](/docs/sdk/js/latest/Sandbox#detach) for resource cleanup.
- We fixed an issue where `readText()` called on a binary-mode Sandbox stream could sometimes return incorrect data.
- Image builds now respect a `image_builder_version` that is specified in the `modal.toml` profile.

### 0.10.0 (2026-08-27)

- Added [`Function.logs`](/docs/sdk/js/latest/Function#logs) and [`FunctionCall.logs`](/docs/sdk/js/latest/FunctionCall#logs) APIs for fetching current and historical logs generated by that object. The `Logs` namespace exposes three methods: use [`fetch`](/docs/sdk/js/latest/Function#logsfetch) for time-based queries, [`tail`](/docs/sdk/js/latest/Function#logstail) for returning the most recent entries, or [`stream`](/docs/sdk/js/latest/Function#logsstream) for fetching entries as they arrive.
- [`sandbox.filesystem.copyFromLocal`](/docs/sdk/js/latest/Sandbox#filesystemcopyfromlocal) / [`writeBytes`](/docs/sdk/js/latest/Sandbox#filesystemwritebytes) / [`writeText`](/docs/sdk/js/latest/Sandbox#filesystemwritetext) now stream data to the Sandbox instead of issuing a request per chunk, making large writes ~2.5× faster.
- [`Function_.updateAutoscaler`](/docs/sdk/js/latest/Function#updateautoscaler) now returns an object containing the current autoscaler settings immediately after applying the change.

## 0.9

### 0.9.0 (2026-07-09)

- [`client.functions.fromName`](/docs/sdk/js/latest/Function#fromname) and [`client.cls.fromName`](/docs/sdk/js/latest/Cls#fromname) now accept an optional `version` parameter to look up a version-pinned Function or Cls.
- [`client.secrets.fromObject`](/docs/sdk/js/latest/Secret#fromobject) is now lazy, so the returned `Secret` has an empty `secretId` until it is first used. Latency for [`Sandbox.experimentalCreate`](/docs/sdk/js/latest/Sandbox#experimentalcreate) and [`Sandbox.exec`](/docs/sdk/js/latest/Sandbox#exec) is improved by sending the secrets directly to the Sandbox and avoiding the secret creation limits.
- [`Function_.withOptions`](/docs/sdk/js/latest/Function#withoptions) and [`Cls.withOptions`](/docs/sdk/js/latest/Cls#withoptions) now accept a `routingRegion` option to override the region the Function's or Cls's inputs and outputs are routed through.
- Added [`Sandbox.filesystem.watch`](/docs/sdk/js/latest/Sandbox#filesystemwatch) to watch a path in the Sandbox for filesystem changes. It yields [`FileWatchEvent`](/docs/sdk/js/latest/FileWatchEvent) objects and supports `recursive`, an event-type `filter`, and a `timeoutMs` bound.
- **Breaking:** [`Sandbox.reloadVolumes`](/docs/sdk/js/latest/Sandbox#reloadvolumes) now blocks until the Volumes have been reloaded, bounded by a new timeout (55 seconds by default) that is configurable via `SandboxReloadVolumesParams.timeoutMs`. If the reload does not complete within that window, a [`TimeoutError`](/docs/sdk/js/latest/Errors#timeouterror) is raised.
- **Breaking:** Renamed the `VolumeMountOptions` type to `VolumeMountOptionsParams`. Update any [`withMountOptions`](/docs/sdk/js/latest/Volume#withmountoptions) type annotations accordingly.

## 0.8

### 0.8.2 (2026-06-29)

- Added [`Sandbox.updateNetworkPolicy`](/docs/sdk/js/latest/Sandbox#updatenetworkpolicy) to update the outbound network policy of a running Sandbox. Both `outboundCidrAllowlist` and `outboundDomainAllowlist` must be provided.

### 0.8.1 (2026-06-25)

- [`Sandbox.createConnectToken`](/docs/sdk/js/latest/Sandbox#createconnecttoken) now accepts an optional `port` parameter on its params object, controlling which container port requests are routed to when using the token. Defaults to 8080.

### 0.8.0 (2026-06-10)

This release primarily contains a number of breaking changes as we continue working towards 1.0.

- Added support for named Images, akin to a Modal-native Image registry, decoupling Image builds from App deployment or Sandbox creation, via [`Image.publish`](/docs/sdk/js/latest/Image#publish) and [`Image.fromName`](/docs/sdk/js/latest/Image#fromname).
- Added support for restricting the _domains_ that processes inside of a Sandbox can connect to, via `outboundDomainAllowlist` in [`Sandbox.create`](/docs/sdk/js/latest/Sandbox#create).
- Added support for dynamic configuration of Functions: [`Function_.withOptions`](/docs/sdk/js/latest/Function#withoptions), [`Function_.withConcurrency`](/docs/sdk/js/latest/Function#withconcurrency), [`Function_.withBatching`](/docs/sdk/js/latest/Function#withbatching), and [`Function_.instance`](/docs/sdk/js/latest/Function#instance).
- Improved reliability when uploading or downloading large data payloads for Function calls.
- Fixed a bug where adding Dockerfile commands to an Image loaded with [`Image.fromId`](/docs/sdk/js/latest/Image#fromid) could fail to use the resolved Image as the base.
- [`Sandbox.exec`](/docs/sdk/js/latest/Sandbox#exec) now rejects a relative `workdir` client-side with [`InvalidError`](/docs/sdk/js/latest/Errors#invaliderror). An empty-string `workdir` is also rejected (pass `undefined` to use the image default).
- **Breaking:** The JS SDK now reads the [Image Builder Version](https://modal.com/docs/guide/images#image-builder-updates) from your [Modal workspace settings](https://modal.com/settings/image-config), like the Python SDK. Previously, the JS SDK was hardcoded to use version `2024.10`. If your workspace configuration uses a different version, your Images will rebuild once (then be cached as usual), so beware that the first run after upgrading may take longer than usual. Note that version `2025.06` has a number of improvements that are specifically oriented towards Sandbox workflows. Accordingly, the fixed `ModalClient.imageBuilderVersion` attribute has been removed in favor of [`ModalClient.getImageBuilderVersion`](/docs/sdk/js/latest/ModalClient#getimagebuilderversion).
- **Breaking:** [`Sandbox.snapshotFilesystem`](/docs/sdk/js/latest/Sandbox#snapshotfilesystem) no longer takes a positional `timeoutMs` argument. The timeout now lives on the params object as `timeoutMs?: number`, bringing the method to parity with [`Sandbox.snapshotDirectory`](/docs/sdk/js/latest/Sandbox#snapshotdirectory). Migrate `sb.snapshotFilesystem(30000, params)` to `sb.snapshotFilesystem({ timeoutMs: 30000, ...params })`.
- **Breaking:** [`Sandbox.snapshotFilesystem`](/docs/sdk/js/latest/Sandbox#snapshotfilesystem) and [`Sandbox.snapshotDirectory`](/docs/sdk/js/latest/Sandbox#snapshotdirectory) now accept an explicit `ttlMs` field (in milliseconds) on their params objects, controlling how long the resulting Image is retained. Both methods default to 30 days. This is a change of default for `snapshotFilesystem`, which previously kept Images indefinitely. Pass `ttlMs: null` to opt out of expiry.
- **Breaking:** [`Sandbox.snapshotDirectory`](/docs/sdk/js/latest/Sandbox#snapshotdirectory) now also has a `timeoutMs` field on its params object with a default of 55s, which brings it to parity with filesystem snapshots. If the snapshot does not return within that window, a [`TimeoutError`](/docs/sdk/js/latest/Errors#timeouterror) is raised. The timeout can be set arbitrarily high to preserve the old behavior of not timing out.
- **Breaking:** [`Sandbox.fromId`](/docs/sdk/js/latest/Sandbox#fromid) no longer checks if the sandbox ID exists. You can run [`poll`](/docs/sdk/js/latest/Sandbox#poll) to get the status of your sandbox.
- **Breaking:** Removed the deprecated low-level file-handle API: `sandbox.open` and `SandboxFile`. Use the [Sandbox Filesystem API](/docs/sdk/js/latest/Sandbox#sandboxfilesystem) instead: `sandbox.filesystem`.
- **Breaking:** Removed the deprecated `volume.readOnly` and `volume.isReadOnly`. Use [`withMountOptions({ readOnly: true })`](/docs/sdk/js/latest/Volume#withmountoptions) instead.
- **Breaking:** Removed the deprecated `cidrAllowlist` parameter from [`sandboxes.create`](/docs/sdk/js/latest/Sandbox#create). Use `outboundCidrAllowlist` instead.
- **Breaking:** Removed the entire deprecated v0.5.0 backwards-compatibility surface: the global `initializeClient()` / `close()` functions and the `ClientOptions` type; the deprecated static factories `App.lookup`, `Function_.lookup`, `Cls.lookup`, `Queue.lookup` / `Queue.ephemeral` / `Queue.delete`, `Volume.fromName` / `Volume.ephemeral`, `Secret.fromName` / `Secret.fromObject`, `Sandbox.fromId` / `Sandbox.fromName` / `Sandbox.list`, `Image.fromId` / `Image.fromRegistry` / `Image.fromAwsEcr` / `Image.fromGcpArtifactRegistry` / `Image.delete`, `Proxy.fromName`, and `FunctionCall.fromId`; the instance shims `app.createSandbox`, `app.imageFromRegistry` / `imageFromAwsEcr` / `imageFromGcpArtifactRegistry`, the public `CloudBucketMount` constructor, and the deprecated `LookupOptions` / `DeleteOptions` / `EphemeralOptions` type aliases. See [`MIGRATION-GUIDE.md`](https://github.com/modal-labs/modal-client/blob/main/MIGRATION-GUIDE.md).

## 0.7

### 0.7.6 (2026-05-21)

- Added the [Sandbox Filesystem API](/docs/sdk/js/latest/Sandbox#sandboxfilesystem), available via `sandbox.filesystem`. The filesystem API contains methods:
  - [`fs.writeText`](/docs/sdk/js/latest/Sandbox#filesystemwritetext): Write UTF-8 to a file in the Sandbox.
  - [`fs.writeBytes`](/docs/sdk/js/latest/Sandbox#filesystemwritebytes): Write binary content to a file in the Sandbox.
  - [`fs.readText`](/docs/sdk/js/latest/Sandbox#filesystemreadtext): Read a file from the Sandbox and return its contents as a UTF-8 string.
  - [`fs.readBytes`](/docs/sdk/js/latest/Sandbox#filesystemreadbytes): Read a file from the Sandbox and return its contents as bytes.
  - [`fs.makeDirectory`](/docs/sdk/js/latest/Sandbox#filesystemmakedirectory): Create a new directory in the Sandbox.
  - [`fs.listFiles`](/docs/sdk/js/latest/Sandbox#filesystemlistfiles): List files and directories in a Sandbox directory.
  - [`fs.stat`](/docs/sdk/js/latest/Sandbox#filesystemstat): Return metadata for a single file, directory, or symlink in the Sandbox.
  - [`fs.copyFromLocal`](/docs/sdk/js/latest/Sandbox#filesystemcopyfromlocal): Copy a local file into the Sandbox.
  - [`fs.copyToLocal`](/docs/sdk/js/latest/Sandbox#filesystemcopytolocal): Copy a file from the Sandbox to a local path.
  - [`fs.remove`](/docs/sdk/js/latest/Sandbox#filesystemremove): Remove a file or directory in the Sandbox.
- Added [`volume.withMountOptions`](/docs/sdk/js/latest/Volume#withmountoptions) to configure mount-time options (`readOnly` and `subPath`) when attaching a Volume to a Function or Sandbox. The `subPath` option mounts a subdirectory of the Volume instead of its root. Calling `withMountOptions` multiple times on the same Volume stacks: fields left unset preserve their previous value.
- Deprecated `Volume.readOnly` in favor of [`withMountOptions({ readOnly: true })`](/docs/sdk/js/latest/Volume#withmountoptions). The old method still works but will be removed in a future release.
- Deprecated `Volume.isReadOnly`; track configured mount options at the call site that configured them instead.

### 0.7.5 (2026-05-19)

- We've improved the reliability of the [`Sandbox.snapshotFilesystem`](/docs/sdk/js/latest/Sandbox#snapshotfilesystem) operation, especially for large snapshots, and we now support setting a `timeoutMs` longer than 55s when necessary.
- Added [`sandbox.unmountImage`](/docs/sdk/js/latest/Sandbox#unmountimage) to remove an image mount from a path in the Sandbox filesystem and reveal the underlying directory again.
- [`sandboxes.create`](/docs/sdk/js/latest/Sandbox#create) now accepts a `tags` parameter to attach key-value tags to the Sandbox at creation time.
- [`sandboxes.create`](/docs/sdk/js/latest/Sandbox#create) now accepts an `inboundCidrAllowlist` parameter to restrict which source IPs can connect inbound to a sandbox's tunnels and connection tokens.
- Renamed `cidrAllowlist` to `outboundCidrAllowlist` to distinguish from the corresponding inbound allowlist.
- The JS SDK can now respond more gracefully to server throttling (e.g., rate limiting) by backing off and automatically retrying.

### 0.7.4 (2026-04-03)

- [`sandboxes.create`](/docs/sdk/js/latest/Sandbox#create) now accepts an `includeOidcIdentityToken` parameter. When enabled, a `MODAL_IDENTITY_TOKEN` environment variable is injected into the sandbox, enabling OIDC-based authentication (e.g., for AWS federation).
- We're introducing a concept of "readiness probes" for `Sandbox`. This feature lets you configure a readiness check on a TCP port, with [`Probe.withTcp`](/docs/sdk/js/latest/Probe#withtcp), or by executing a process, with [`Probe.withExec`](/docs/sdk/js/latest/Probe#withexec). Calling [`sb.waitUntilReady()`](/docs/sdk/js/latest/Sandbox#waituntilready) will block until the Probe succeeds.

### 0.7.3 (2026-03-12)

- Migrated the SDK from `github.com/modal-labs/libmodal` to `github.com/modal-labs/modal-client`.

### 0.7.2 (2026-02-26)

- Updated `Sandbox` methods to wait for newly created sandboxes to be ready and not error immediately when it's not available yet.
- Fixed a bug so that canceling `sandbox.stdout` or `sandbox.stderr` cleans up background resources.
- Updated `Sandbox` to raise a better error when the sandbox was terminated.

### 0.7.1 (2026-02-23)

- Fixed regression in `Sandbox.exec` where it threw a `ChannelCredentials` type error.

### 0.7.0 (2026-02-23)

- Added [`Sandbox.mountImage`](/docs/sdk/js/latest/Sandbox#mountimage), which mounts an Image to a path in the Sandbox's filesystem.
- Added [`Sandbox.snapshotDirectory`](/docs/sdk/js/latest/Sandbox#snapshotdirectory), which snapshots a directory in the running sandbox and creates a new Image from it.
- Upgraded [`Sandbox.exec`](/docs/sdk/js/latest/Sandbox#exec), bringing improved performance and reliability.
- Added a [`sandbox.detach`](/docs/sdk/js/latest/Sandbox#detach) to disconnect your client from the sandbox and clean up any resources associated with the connection. We **strongly recommend** calling `detach` after you are done interacting with the sandbox. `detach` does not close streams from `Sandbox.stdout`. These streams should be closed using their `close` method.
- [`Sandbox.terminate`](/docs/sdk/js/latest/Sandbox#terminate) detaches by default. To interact with a running sandbox, use [`sandboxes.fromId`](/docs/sdk/js/latest/Sandbox#fromid) to create a new Sandbox object.
- [`Sandbox.terminate`](/docs/sdk/js/latest/Sandbox#terminate) now accepts a `wait` parameter to wait for the sandbox to terminate and return the exit code.

**Breaking changes:**

- Added a `sandbox.detach` to disconnect your client from the sandbox and clean up any resources associated with the connection. We **strongly recommend** calling `detach` after you are done interacting with the sandbox.

## 0.6

### 0.6.3 (2026-02-18)

- Fixed a bug where deleting a Volume, Queue, or Secret with `allowMissing=true` could still raise a `NOT_FOUND` error.
- Improved handling of degraded HTTP/2 connections, which addresses intermittent RST_STREAM errors.

### 0.6.2 (2026-02-09)

- Improved reliability for reading streams from `sandbox.stdout` and `sandbox.stderr`.

### 0.6.1 (2026-01-30)

- Added custom domains to [`sandboxes.create`](/docs/sdk/js/latest/Sandbox#create). Note that Sandbox custom domains work differently from Function custom domains and must currently be set up manually by Modal; please get in touch if this feature interests you.

### 0.6.0 (2025-12-10)

- Added `enable_docker` experimental option to `Sandbox.create`.

**Breaking changes:**

- Changed Sandbox parameter defaults to be consistent with the Python SDK:
  - Set default Sandbox timeout to 5 minutes (was previously 10 minutes).
  - Leave the Sandbox entrypoint args empty by default (was previously `["sleep", "48h"]`).

## 0.5

### 0.5.6 (2025-12-02)

- Added [`Sandbox.createConnectToken`](/docs/sdk/js/latest/Sandbox#createconnecttoken).

### 0.5.5 (2025-11-25)

- Test clean-ups: ensure we always terminate Sandboxes, close ephemeral objects, etc.
- Updated the API for creating [`CloudBucketMount`](/docs/sdk/js/latest/CloudBucketMount)s, using the same `modal.cloudBucketMounts.create()` pattern as other Modal objects, bringing it in line with the Go SDK.
- Aligned the way the JS SDK handles empty/missing fields in gRPC messages, so the behavior is identical to the Python SDK.

### 0.5.4 (2025-11-10)

- Added deletion methods for [`Volume`](/docs/sdk/js/latest/Volume#delete) and [`Secret`](/docs/sdk/js/latest/Secret#delete) objects and updated the deletion methods on [`Queue`](/docs/sdk/js/latest/Queue#delete) objects to support idempotent deletion via the `allowMissing` parameter.

### 0.5.3 (2025-11-08)

- No changes affecting the JS SDK.

### 0.5.2 (2025-11-04)

- Allow adding custom gRPC interceptors when creating a Modal client, to allow instrumentation, custom telemetry, etc.

### 0.5.1 (2025-11-03)

- Improved the error message when calling a webhook Function as a normal Function.
- Allow customizing the config file path via `MODAL_CONFIG_PATH` environment variable (defaults to `~/.modal.toml`).
- Added support for passing `MODAL_LOGLEVEL=debug` environment variable to also log debug logs, incl. all gRPC calls, etc.

### 0.5.0 (2025-10-28)

The first beta release of the Modal SDK for JS (graduating from alpha). See the [Migration Guide](https://github.com/modal-labs/modal-client/blob/main/MIGRATION-GUIDE.md) for a detailed list of breaking changes.

- The SDK now exposes a central [`ModalClient`](/docs/sdk/js/latest/ModalClient) object as the main entry point for interacting with Modal resources.
- The interface for working with Modal object instances (Functions, Sandboxes, Images, etc.) is largely the same as before, with some naming changes.
- Calling deployed Functions and classes now uses a new protocol for payload serialization which requires the deployed apps to use the Modal Python SDK 1.2 or newer.
- Internally removed the global client (and config/profile data in global scope), moving all that to the Client type.
- Consistent parameter naming across the JS and Go SDKs: all `Options` interfaces renamed to `Params`.
- Added explicit unit suffixes to all parameters that represent durations (in milliseconds, suffixed with `Ms`) or memory amounts (in MiB, suffixed with `MiB`).

Additional new features:

- Added support for setting CPU and memory limits when creating Sandboxes and Cls instances.

## 0.3

### 0.3.25 (2025-10-08)

- Fixed a bug related to unpickling objects from Python (Function calls, Queues, etc.), where integers between 32768 and 65535 were incorrectly decoded as signed integers.
- Internal updates for how authentication tokens are handled for input plane clients.

### 0.3.24 (2025-09-19)

- Added an `env` parameter to several methods, as a convenience for passing environment variables into Sandboxes, etc.
- Added [`Sandbox.getTags()`](/docs/sdk/js/latest/Sandbox#gettags).

### 0.3.23 (2025-09-15)

- Added support for PTYs in Sandboxes.

### 0.3.22 (2025-09-11)

- Added [`Image.dockerfileCommands()`](/docs/sdk/js/latest/Image#dockerfilecommands).

### 0.3.21 (2025-09-08)

- Added support for setting idle timeout when creating Sandboxes.

### 0.3.20 (2025-09-02)

- Added [`Image.delete()`](/docs/sdk/js/latest/Image#delete).
- Changed [`Image.fromId()`](/docs/sdk/js/latest/Image#fromid) to throw a [`NotFoundError`](/docs/sdk/js/latest/Errors#notfounderror) if the Image does not exist.

### 0.3.19 (2025-08-26)

- [`Sandbox.exec`](/docs/sdk/js/latest/Sandbox#exec) now correctly accepts a list of Secrets.

### 0.3.18 (2025-08-26)

- Added [`Image.build`](/docs/sdk/js/latest/Image#build).
- Added [`Image.fromId`](/docs/sdk/js/latest/Image#fromid).
- Added support for instantiating a Cls with custom options, using [`Cls.withOptions()`](/docs/sdk/js/latest/Cls#withoptions)/[`.withConcurrency()`](/docs/sdk/js/latest/Cls#withconcurrency)/[`.withBatching()`](/docs/sdk/js/latest/Cls#withbatching).
- Added support for [Named Sandboxes](https://modal.com/docs/guide/sandbox#named-sandboxes) (example in [`examples/sandbox-named.ts`](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-named.ts)).
- Added support for [`Volume.ephemeral()`](/docs/sdk/js/latest/Volume#ephemeral).

### 0.3.17 (2025-08-22)

- Added support for more parameters to [`Sandbox.create()`](/docs/sdk/js/latest/Sandbox#create):
  - `blockNetwork`: Whether to block all network access from the Sandbox.
  - `cidrAllowlist`: List of CIDRs the Sandbox is allowed to access.
  - `gpu`: GPU reservation for the Sandbox (e.g. "A100", "T4:2", "A100-80GB:4").
  - `cloud`: Cloud provider to run the Sandbox on.
  - `regions`: Region(s) to run the Sandbox on.
  - `verbose`: Enable verbose logging.
  - `proxy`: Connect a Modal Proxy to a Sandbox.
  - `workdir`: Set the working directory.
- Added support for mounting [`CloudBucketMount`](/docs/sdk/js/latest/CloudBucketMount)s to Sandboxes.
- Added top-level Image objects that are lazy. The Images are built when creating a Sandbox.
  - [`Image.fromRegistry`](/docs/sdk/js/latest/Image#fromregistry)
  - [`Image.fromAwsEcr`](/docs/sdk/js/latest/Image#fromawsecr)
  - [`Image.fromGcpArtifactRegistry`](/docs/sdk/js/latest/Image#fromgcpartifactregistry)
- Added [`Secret.fromObject()`](/docs/sdk/js/latest/Secret#fromobject) to create a Secret from key-value pairs (like `from_dict()` in Python).
- Added `name` field to `App`s, `Sandbox`es, `Secret`s, `Volume`s, and `Queue`s.
- Added support for [`Function.getCurrentStats()`](/docs/sdk/js/latest/Function#getcurrentstats).
- Added support for [`Function.updateAutoscaler()`](/docs/sdk/js/latest/Function#updateautoscaler).
- Added support for [`Function.getWebURL()`](/docs/sdk/js/latest/Function#getweburl).
- Added support for `Volume.readOnly()`.
- Added support for [setting tags](/docs/sdk/js/latest/Sandbox#settags) on Sandboxes, and for [listing Sandboxes](/docs/sdk/js/latest/Sandbox#list) (by tag).

### 0.3.16 (2025-08-07)

- Added support for [getting Sandboxes from an ID](/docs/sdk/js/latest/Sandbox#fromid).

### 0.3.15 (2025-07-23)

- Added support for [snapshotting the filesystem of a Sandbox](/docs/sdk/js/latest/Sandbox#snapshotfilesystem).
- Added support for [polling Sandboxes](/docs/sdk/js/latest/Sandbox#poll) to check if they are still running, or get the exit code.
- Added support to execute commands in Sandboxes with Secrets.
- Added support for creating Sandboxes with Secrets.

### 0.3.14 (2025-07-07)

- Added support for setting up [Tunnels](/docs/sdk/js/latest/Sandbox#tunnels) to expose live TCP ports for Sandboxes.

### 0.3.13 (2025-07-03)

- Fixed calls of Cls with experimental `input_plane_region` option.

### 0.3.12 (2025-07-02)

- Added support for passing a Secret to `imageFromRegistry()` to pull images from private registries.
- Added support for creating Images from Google Artifact Registry with `imageFromGcpArtifactRegistry()`.
- Added experimental support for calling remote Functions deployed with the `input_plane_region` option in Python.

### 0.3.11 (2025-06-30)

- Added `initializeClient()` to initialize the client at runtime with credentials.
- The client library no longer fails at startup if no token ID / Secret is provided. Instead, it will throw an error when trying to use the client.

### 0.3.10 (2025-06-28)

- Added `workdir` and `timeout` options to `ExecOptions` for Sandbox processes.

### 0.3.9 (2025-06-27)

- Added support for Sandbox filesystem.

### 0.3.8 (2025-06-24)

- Added support for CommonJS format / `require()`. Previously, the JS SDK only supported ESM `import`.

### 0.3.7 (2025-06-18)

- Added support for creating Images from AWS ECR with `App.imageFromAwsEcr()`.
- Added support for accessing Modal Secrets with `Secret.fromName()`.
- Fixed serialization of some pickled objects (negative ints, dicts).

### 0.3.6 (2025-06-09)

- Added support for the [`Queue`](/docs/sdk/js/latest/Queue) object to manage distributed FIFO queues.
  - Queues have a similar interface as Python, with [`put()`](/docs/sdk/js/latest/Queue#put) and [`get()`](/docs/sdk/js/latest/Queue#get) being the primary methods.
  - You can put structured objects onto Queues, with limited support for the pickle format.
- Added [`InvalidError`](/docs/sdk/js/latest/Errors#invaliderror), [`QueueEmptyError`](/docs/sdk/js/latest/Errors#queueemptyerror), and [`QueueFullError`](/docs/sdk/js/latest/Errors#queuefullerror) to support Queues.
- Fixed a bug that produced incorrect bytecode for bytes objects.

### 0.3.5 (2025-05-30)

- Added support for spawning Functions with [`Function_.spawn()`](/docs/sdk/js/latest/Function#spawn).

### 0.3.4 (2025-05-06)

- Added feature for looking up and calling remote classes via the [`Cls`](/docs/sdk/js/latest/Cls) object.

### 0.3.3 (2025-05-02)

- Support calling remote Functions with arguments greater than 2 MiB in byte payload size.

### 0.3.2 (2025-04-29)

- First public release
- Basic [`Function`](/docs/sdk/js/latest/Function), [`Sandbox`](/docs/sdk/js/latest/Sandbox), [`Image`](/docs/sdk/js/latest/Image), and [`ContainerProcess`](/docs/sdk/js/latest/ContainerProcess) support
