# SDK development changelogs

User-facing updates in the current development versions of our SDKs are tracked here.

Draft releases notes should be added as part of the PR introducing the change. During a release, the notes are moved to the language-specific `CHANGELOG.md` files and edited for publication.

## Python

- Added read-only `Function.name` and `Server.name` properties for accessing Function and Server names.
- Fixed Sandbox operations and other Modal calls occasionally failing with `AttributeError: 'Connection' object has no attribute '_transport'`.
- Minor **breaking** change: `Sandbox.from_id()` now constructs a Sandbox handle without any server side validation or status inspection. The `returncode` attribute is now `None` until the first `poll()` or `wait()` operation, even if the sandbox has terminated. Errors for unknown IDs surface on the first operation. `Sandbox.from_id.aio()` is deprecated; use `Sandbox.from_id()` directly, including in async code.
- **Breaking:** the `sub` claim of a Sandbox's OIDC identity token (`MODAL_IDENTITY_TOKEN`, and the token a `CloudBucketMount` uses to assume a role) now names the Sandbox and container instead of their ids, so a trust policy can be written before the Sandbox exists. `sandbox_id` leaves the `sub` and `container_id` moves to the end:

  ```
  # Before
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_id:<sb>:container_id:<ta>
  # After
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_name:<sandbox_name>:container_name:<container_name>:container_id:<ta>
  ```

  `<sandbox_name>` is the `name` passed to `Sandbox.create()`, and the segment is omitted for an unnamed Sandbox; `<container_name>` is `main` or the sidecar's name. Prefix patterns such as `...:app_name:my-app:*` keep matching. `StringEquals` conditions and patterns containing `:sandbox_id:` stop matching; pin the workspace, environment and app and end the pattern in `:container_id:*` instead, for example `...:app_name:my-app:sandbox_name:prod-*:container_name:main:container_id:*`. Function and image build tokens are unchanged. Sandboxes created with an earlier SDK version keep the previous format. A Sandbox keeps its format when restored from a snapshot, and its sidecars use the same format, whichever SDK version restores it or adds them.
- NetworkFileSystem has been retired. Removed `modal.NetworkFileSystem`, the `network_file_systems` parameter of `App.function()`, `App.cls()`, `Image.run_function()` and `Sandbox.create()`, and the `modal nfs` CLI.
- The client requires Python >=3.11; Python 3.10 and Images using Python 3.10 are not supported. The minimum supported protobuf version is 4.21.3.
- Added `modal.Image.objects.delete(image_id)` to delete an Image or a Sandbox filesystem or directory snapshot by ID. It replaces the deprecated `modal.experimental.image_delete()`.
- Added a `platform` parameter (`"linux/amd64"` or `"linux/arm64"`) to `Image.from_registry()`, `Image.from_dockerfile()`, `Image.debian_slim()`, `Image.micromamba()` and `Image.from_scratch()`, and a `--platform` option to `modal shell`, `modal image pull` and `modal image build`. Without `platform`, `Image.debian_slim()`, `Image.micromamba()` and `Image.from_scratch()` stay `linux/amd64`. Layers added to an Image, and the Functions and Sandboxes that use it, run on the platform of the Image.
- Added an `allow_pickle` parameter to `@app.cls`, which defaults to True. With `allow_pickle=False`, no method accepts or returns pickled payloads: methods reject pickled inputs and never pickle their return values or exceptions, and constructor parameters are never pickled. Its containers also turn off the `allow_pickle` setting, so Function calls the class's methods make don't serialize their inputs with pickle. Classes with web, generator or batched methods don't support it.
- Added an `allow_pickle` parameter to `@app.function`, which defaults to True. A Function defined with `allow_pickle=False` never accepts or returns pickled payloads: it rejects pickled inputs and never pickles its return values or exceptions. Its containers also turn off the `allow_pickle` setting, so Function calls its code makes don't serialize their inputs with pickle. It isn't supported for web functions, generators or batched functions.
- Added `modal.exception.FunctionCallError`, a subclass of `RemoteError` raised when a Function call fails and its exception isn't unpickled locally, e.g. when the caller turns off the `allow_pickle` setting or the Function returns its failure without a pickled exception. It describes the remote exception with `exception_repr` and `remote_traceback`.
- Added an `allow_pickle` setting (`MODAL_ALLOW_PICKLE` environment variable), which defaults to True. When it's off, Function calls from that process (`.remote()`, `.spawn()`, `.map()` and related methods, as well as `Image.run_function` arguments) send their arguments without pickle and raise an error if the target Function can't accept inputs without pickle. Results are never unpickled: a pickled result raises an error, and a remote exception is raised as a `FunctionCallError` describing it. `Dict` and `Queue` operations that return stored keys or values (`Dict.get`, `Dict.pop`, `Dict.keys`, `Dict.values`, `Dict.items`, `Queue.get`, `Queue.get_many` and `Queue.iterate`) raise an error, since those are always pickled. Operations that only store or look up keys and values, such as `Dict.put`, `Dict.update`, `Dict.contains` and `Queue.put`, still work.
- Deprecated the experimental `_experimental_restrict_output` parameter of `@app.function` and `@app.cls`. Set `allow_pickle=False` instead, which also rejects pickled inputs. `allow_pickle=False` isn't supported for web functions, generators or batched functions.
- Deprecated the `payload_format` setting (`MODAL_PAYLOAD_FORMAT` environment variable). Setting it now issues a deprecation warning, and it will be ignored in a future release. To call Functions without pickle, turn off the `allow_pickle` setting instead.
- Added `Workspace.audit_logs.fetch()` and `Workspace.audit_logs.count()` to read and count workspace audit events from the SDK. Counting requires an explicit `since` datetime. The `modal workspace audit-logs` CLI streams full events as newline-delimited JSON.
- Added `modal workspace audit-logs --csv` to export workspace audit events as CSV.
- `Sandbox.wait_until_ready()` now works without a readiness probe, returning when the Sandbox has started.
- `Sandbox.create()` now accepts a list of GPU types in order of preference for `gpu`, e.g. `gpu=["h100", "a100-80gb"]`, like GPU fallbacks for Functions. `modal shell` on a Function with GPU fallbacks now starts a shell with the same fallbacks instead of failing.
- Fixed a bug where `.map()`, `.starmap()`, and `.for_each()` could hang indefinitely when called with no inputs.
- Limited memory used by concurrent multipart uploads of local files, reducing the risk of running out of memory when adding large files to an Image.
- Fixed a bug where `.map()`, `.starmap()`, and `.for_each()` could retry an input indefinitely after repeated container crashes. An input now fails with `InternalFailure` after eight such failures, and these failures no longer use up the Function's `Retries` budget.
- Instances of `modal.parameter()` classes that are created before the App is running now validate and encode their parameters the same way as instances created afterwards. Positional arguments and values that don't match the declared parameter type now raise an error when the instance is created, instead of being passed through to the container.
- Fixed classes whose `modal.parameter()` declarations are all inherited from a base class: they previously failed with a `TypeError` when the instance was constructed in the container. Inherited parameters are now type-checked when the class is decorated, and `@app.server` classes reject inherited parameters.
- Updated `modal workspace member-tokens delete` and `Workspace.member_tokens.delete()` such that they can now take in multiple token IDs for batch deletion.
- Added `Workspace.service_users.rotate()` and `modal workspace service-users rotate` to easily rotate Service User credentials.
- Deprecated `ServiceUserInfo.token_id` and added `ServiceUserInfo.tokens`.
- Added `modal.OutboundPolicy` and `modal.OutboundRoute`, set with `Sandbox.create(outbound_policy=...)` and replaced on a running Sandbox with `Sandbox.set_outbound_policy()`. An outbound policy is an ordered list of routes that decides, by IP range or domain, which outbound traffic from a Sandbox is allowed or blocked. HTTPS routes can also set headers on matching requests from a Secret's values without the Secret entering the Sandbox; header replacements are in public beta.
- Deprecated the `outbound_cidr_allowlist` and `outbound_domain_allowlist` parameters of `Sandbox.create()` and `Sandbox._experimental_set_outbound_network_policy()` in favor of `outbound_policy` and `Sandbox.set_outbound_policy()`. They will be removed in a future release.
- Deprecated `modal.experimental.OutboundPolicy`: `Sandbox.create(_experimental_outbound_policy=...)` and `Sandbox._experimental_update_outbound_policy()` will be removed in modal 1.7.0. Use `outbound_policy` with `modal.OutboundRoute.https(..., header_replacements=...)` routes instead.

## JS

- **Breaking:** the `sub` claim of a Sandbox's OIDC identity token (`MODAL_IDENTITY_TOKEN`, and the token a `CloudBucketMount` uses to assume a role) now names the Sandbox and container instead of their ids, so a trust policy can be written before the Sandbox exists. `sandbox_id` leaves the `sub` and `container_id` moves to the end:

  ```
  # Before
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_id:<sb>:container_id:<ta>
  # After
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_name:<sandbox_name>:container_name:<container_name>:container_id:<ta>
  ```

  `<sandbox_name>` is the `name` passed to `client.sandboxes.create()`, and the segment is omitted for an unnamed Sandbox; `<container_name>` is `main` or the sidecar's name. Prefix patterns such as `...:app_name:my-app:*` keep matching. `StringEquals` conditions and patterns containing `:sandbox_id:` stop matching; pin the workspace, environment and app and end the pattern in `:container_id:*` instead, for example `...:app_name:my-app:sandbox_name:prod-*:container_name:main:container_id:*`. Function and image build tokens are unchanged. Sandboxes created with an earlier SDK version keep the previous format. A Sandbox keeps its format when restored from a snapshot, and its sidecars use the same format, whichever SDK version restores it or adds them.
- `client.images.fromRegistry()` now selects the registry auth type (AWS ECR, GCP Artifact Registry, or username and password) from the keys of its Secret, as `Image.from_registry()` does in Python. A Secret with the keys for none or more than one of these makes the build fail with `InvalidError`.
- Added a `platform` option (`"linux/amd64"` or `"linux/arm64"`) to `client.images.fromRegistry()`, which now also takes `{ secret, platform }` as its second argument; a `Secret` as the second argument still works.
- `client.sandboxes.create()` now accepts a list of GPU types in order of preference for `gpu`, e.g. `gpu: ["H100", "A100-80GB"]`.
- Added `OutboundPolicy` and `OutboundRoute`, set with the `outboundPolicy` option of `client.sandboxes.create()` and replaced on a running Sandbox with `Sandbox.setOutboundPolicy()`. An outbound policy is an ordered list of routes that decides, by IP range or domain, which outbound traffic from a Sandbox is allowed or blocked. HTTPS routes can also set headers on matching requests from a Secret's values without the Secret entering the Sandbox; header replacements are in public beta.
- Deprecated the `outboundCidrAllowlist` and `outboundDomainAllowlist` options of `client.sandboxes.create()` and `Sandbox.updateNetworkPolicy()` in favor of `outboundPolicy` and `Sandbox.setOutboundPolicy()`. They log a warning and will be removed in a future release.
- Deprecated `ExperimentalOutboundPolicy`: the `experimentalOutboundPolicy` option of `client.sandboxes.create()` and `Sandbox.experimentalUpdateOutboundPolicy()` log a warning and will be removed in version 0.12.0. Use `outboundPolicy` with `OutboundRoute.https({ domains, headerReplacements })` routes instead.
- `Function.remote()` on a Function that isn't on the input plane now throws `InternalFailure` when Modal reports an internal failure. It used to retry through an RPC the server no longer accepts, which ended in a gRPC error instead.

## Go

- **Breaking:** the `sub` claim of a Sandbox's OIDC identity token (`MODAL_IDENTITY_TOKEN`, and the token a `CloudBucketMount` uses to assume a role) now names the Sandbox and container instead of their ids, so a trust policy can be written before the Sandbox exists. `sandbox_id` leaves the `sub` and `container_id` moves to the end:

  ```
  # Before
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_id:<sb>:container_id:<ta>
  # After
  modal:workspace_id:<ws>:environment_name:<env>:app_name:<app>:sandbox_name:<sandbox_name>:container_name:<container_name>:container_id:<ta>
  ```

  `<sandbox_name>` is the `Name` passed to `Sandboxes.Create()`, and the segment is omitted for an unnamed Sandbox; `<container_name>` is `main` or the sidecar's name. Prefix patterns such as `...:app_name:my-app:*` keep matching. `StringEquals` conditions and patterns containing `:sandbox_id:` stop matching; pin the workspace, environment and app and end the pattern in `:container_id:*` instead, for example `...:app_name:my-app:sandbox_name:prod-*:container_name:main:container_id:*`. Function and image build tokens are unchanged. Sandboxes created with an earlier SDK version keep the previous format. A Sandbox keeps its format when restored from a snapshot, and its sidecars use the same format, whichever SDK version restores it or adds them.
- `Images.FromRegistry()` now selects the registry auth type (AWS ECR, GCP Artifact Registry, or username and password) from the keys of `ImageFromRegistryParams.Secret`, as `Image.from_registry()` does in Python. A Secret with the keys for none or more than one of these makes `Build` fail with `InvalidError`.
- Added a `Platform` field (`"linux/amd64"` or `"linux/arm64"`) to `ImageFromRegistryParams`.
- Added `GPUs` to `SandboxCreateParams`: a list of GPU types in order of preference, e.g. `GPUs: []string{"H100", "A100-80GB"}`. It cannot be used with `GPU`.
- Added `OutboundPolicy` and its route types, set with the `OutboundPolicy` field of `SandboxCreateParams` and replaced on a running Sandbox with `Sandbox.SetOutboundPolicy()`. An outbound policy is an ordered list of routes that decides, by IP range or domain, which outbound traffic from a Sandbox is allowed or blocked. HTTPS routes can also set headers on matching requests from a Secret's values without the Secret entering the Sandbox; header replacements are in public beta.
- Deprecated the `OutboundCIDRAllowlist` and `OutboundDomainAllowlist` fields of `SandboxCreateParams` and `Sandbox.UpdateNetworkPolicy()` in favor of `OutboundPolicy` and `Sandbox.SetOutboundPolicy()`. They log a warning and will be removed in a future release.
- Deprecated `ExperimentalOutboundPolicy`: the `ExperimentalOutboundPolicy` field of `SandboxCreateParams` and `Sandbox.ExperimentalUpdateOutboundPolicy()` log a warning and will be removed in version 0.12.0. Use `OutboundPolicy` with `OutboundRouteHTTPS` routes that set `HeaderReplacements` instead.
- `Function.Remote()` on a Function that isn't on the input plane now returns `InternalFailure` when Modal reports an internal failure. It used to retry through an RPC the server no longer accepts, which ended in a gRPC error instead.
