# Modal JavaScript SDK

[![JS Reference Documentation](https://img.shields.io/badge/docs-reference-blue)](https://modal.com/docs/sdk/js)
[![npm Version](https://img.shields.io/npm/v/modal.svg)](https://www.npmjs.org/package/modal)
[![npm Downloads](https://img.shields.io/npm/dm/modal.svg)](https://www.npmjs.com/package/modal)

The [Modal](https://modal.com/) JavaScript SDK provides convenient, on-demand
access to serverless cloud compute on Modal from JS/TS projects. Use it to
safely run arbitrary code in Modal Sandboxes, call Modal Functions, and interact
with Modal resources.

It comes with built-in TypeScript type definitions.

We're approaching feature parity with the main
[Modal Python SDK](https://github.com/modal-labs/modal-client), although
defining Modal Functions will likely remain exclusive to Python.

## Installation

Install this in any server-side Node.js / Deno / Bun project.

```bash
npm install modal
```

npm package: https://www.npmjs.com/package/modal

## Requirements

Node 22 or later. We bundle both ES Modules and CommonJS formats, so you can
load the package with either `import` or `require()` in any project.

## TLS certificate trust

To trust a private CA for the Modal API and HTTPS data transfers, set
`MODAL_EXTRA_CA_CERT_FILE` to a PEM bundle or `MODAL_EXTRA_CA_CERT_DIR` to an
OpenSSL-hashed certificate directory (`openssl rehash /path/to/certs`).
You can also set `extra_ca_cert_file` or `extra_ca_cert_dir` in your
`.modal.toml` profile. Environment variables take precedence. Either or both
settings add trust without replacing the runtime's default roots.

## Documentation

See the main [Modal documentation](https://modal.com/docs) and
[user guides](https://modal.com/docs/guide) for high-level overviews. For
details, see the
[API reference documentation for JS](https://modal.com/docs/sdk/js).

We also provide a number of examples:

- [Call a deployed Function](https://github.com/modal-labs/modal-client/blob/main/js/examples/function-call.ts)
- [Spawn a deployed Function](https://github.com/modal-labs/modal-client/blob/main/js/examples/function-spawn.ts)
- [Call a deployed Cls](https://github.com/modal-labs/modal-client/blob/main/js/examples/cls-call.ts)
- [Call a deployed Cls, and override its options](https://github.com/modal-labs/modal-client/blob/main/js/examples/cls-call-with-options.ts)
- [Call a deployed Cls, and override its routing region](https://github.com/modal-labs/modal-client/blob/main/js/examples/cls-routing-region.ts)
- [Create a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox.ts)
- [Create a named Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-named.ts)
- [Create a Sandbox with GPU](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-gpu.ts)
- [Create a Sandbox using a private image from AWS ECR](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-private-image.ts)
- [Run a Sidecar and snapshot its filesystem](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-sidecar.ts)
- [Persist a workspace across Sidecars](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-sidecar-directory-snapshot.ts)
- [Mount a Volume in a Sidecar](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-sidecar-volume.ts)
- [Mount a cloud bucket in a Sidecar](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-sidecar-cloud-bucket.ts)
- [Give a Sidecar its own identity token](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-sidecar-identity-token.ts)
- [Take a snapshot of the filesystem of a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-filesystem-snapshot.ts)
- [Snapshot the filesystem of a Sandbox when it exits](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-exit-snapshot.ts)
- [Snapshot a directory, and mount it in a running Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-directory-snapshot.ts)
- [Snapshot and restore a directory with a customer-supplied encryption key](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-directory-snapshot-csek.ts)
- [Execute Sandbox commands](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-exec.ts)
- [Running a coding agent in a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-agent.ts)
- [Check the status and exit code of a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-poll.ts)
- [Access Sandbox filesystem](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-fs.ts)
- [Expose ports on a Sandbox using Tunnels](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-tunnels.ts)
- [Create connect tokens for a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-connect-token.ts)
- [Include Secrets in Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-secrets.ts)
- [Mount a Volume to a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-volume.ts),
  and same but
  [with an ephemeral Volume](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-volume-ephemeral.ts)
- [Mount a cloud bucket to a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-cloud-bucket.ts)
- [Update the outbound network policy of a running Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-network-policy.ts)
- [Eagerly build an Image for a Sandbox](https://github.com/modal-labs/modal-client/blob/main/js/examples/sandbox-prewarm.ts)
- [Building custom Images](https://github.com/modal-labs/modal-client/blob/main/js/examples/image-building.ts)
- [Add telemetry and tracing with custom middleware](https://github.com/modal-labs/modal-client/blob/main/js/examples/telemetry.ts)
- [Configure a client with OAuth credentials](https://github.com/modal-labs/modal-client/blob/main/js/examples/custom-client.ts)

### Configuration

The config file path can be customized via `MODAL_CONFIG_PATH` (defaults to
`~/.modal.toml`).

### Authenticating with Modal

You also need to authenticate with Modal (see
[Getting started](https://modal.com/docs/guide#getting-started)). Either sign in
with the Modal CLI using `pip install modal && modal setup`, or in machine
environments set these environment variables:

```bash
# Replace these with your actual token!
export MODAL_TOKEN_ID=ak-NOTAREALTOKENSTRINGXYZ
export MODAL_TOKEN_SECRET=as-FAKESECRETSTRINGABCDEF
```

A short-lived access token, obtained by exchanging an OIDC identity token with
Modal, can instead set `MODAL_ACCESS_TOKEN`. The client never renews the token.
Once it expires, exchange a new identity token and construct a new client. Pass
`accessToken` to `ModalClient` to provide one in code.

OAuth integrations can instead set `MODAL_OAUTH_REFRESH_TOKEN`,
`MODAL_OAUTH_CLIENT_ID`, and `MODAL_OAUTH_JWT_KEY` (an unencrypted RSA private
key in PEM). See the
[custom client example](https://github.com/modal-labs/modal-client/blob/main/js/examples/custom-client.ts)
for explicit client configuration.

### Telemetry and Observability

The Modal JavaScript SDK supports custom gRPC middleware for telemetry, tracing,
and observability. You can add custom middleware to measure API call latency,
trace requests, and integrate with observability tools like OpenTelemetry,
DataDog, and others. See the
[telemetry example](https://github.com/modal-labs/modal-client/blob/main/js/examples/telemetry.ts)
for more details.

## Support

For usage questions and other support, please reach out on the
[Modal Community Slack](https://modal.com/slack).
