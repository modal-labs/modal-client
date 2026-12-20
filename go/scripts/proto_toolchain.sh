#!/bin/bash
# Shared Go proto toolchain. Downloads a pinned protoc and installs the pinned
# protoc-gen-go / protoc-gen-go-grpc plugins into a local cache, then exposes
# their paths so the pinned versions and checksums live in exactly one place.
#
# Sourced by client/go/scripts/gen-proto.sh and go/proto/protoc.sh. It lives
# under client/go/scripts/ because client/go/ is mirrored to the public
# modal-client repo, where gen-proto.sh must run self-contained; the
# monorepo-only go/proto/protoc.sh sources it via a relative path.
#
# Source with a supported release version to select a different pinned protoc.
#
# After sourcing, the caller can use:
#   PROTOC      path to the selected protoc binary
#   TOOLS_BIN   directory containing protoc-gen-go and protoc-gen-go-grpc
# The caller is responsible for `set -o errexit`/`pipefail`; this assumes both.

# Default tool versions. These MUST match the versions baked into the checked-in
# client/go *.pb.go headers and the hermetic Bazel generation
# (//client/go/proto/modal_proto:proto_generated); otherwise regeneration
# produces spurious version-header and codegen churn, and CI's generated-code
# check fails. Bazel builds protoc-gen-go from the google.golang.org/protobuf
# version in go/go.mod, so PROTOC_GEN_GO_VERSION must equal that version. Whatever protoc and
# plugins happen to be on PATH are deliberately ignored, so the output is
# reproducible regardless of the developer's local toolchain.
PROTOC_VERSION="${1:-21.6}"
PROTOC_GEN_GO_VERSION=v1.36.12
PROTOC_GEN_GO_GRPC_VERSION=v1.6.2

# protoc release archive name for this platform.
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  protoc_plat=linux-x86_64 ;;
  Linux-aarch64) protoc_plat=linux-aarch_64 ;;
  Darwin-x86_64) protoc_plat=osx-x86_64 ;;
  Darwin-arm64)  protoc_plat=osx-aarch_64 ;;
  *) echo "proto_toolchain.sh: unsupported platform $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

# Release archive SHA-256 digests in base64.
case "$PROTOC_VERSION/$protoc_plat" in
  21.6/linux-x86_64)   protoc_sha256="sha256-ap/DY2Oi0F1z/DY6Rs1X2EkGjTMwXbOfd9qsi6Bz6Bg=" ;;
  21.6/linux-aarch_64) protoc_sha256="sha256-T6l5fr85Fofjk5flgivdAluRlwXtR/h04lG6dJyXv0k=" ;;
  21.6/osx-x86_64)     protoc_sha256="sha256-RayeZprwcIpHICHv4YdTx5V8Lz01kQAgL4DTCcHDlwg=" ;;
  21.6/osx-aarch_64)   protoc_sha256="sha256-D/GVg2LbcWuTE1zNsQhL3MsOtCAoTc6CA4NchXLKvgs=" ;;
  34.0/linux-x86_64)   protoc_sha256="sha256-6akbb8/kF37CzTX8jxXB6BH6Ds3vk3J1XNbTUT1fqqs=" ;;
  34.0/linux-aarch_64) protoc_sha256="sha256-8Liq0ovl6mFQwIL5asV+AoFUr7nuKfTOCStaOd+K5sg=" ;;
  34.0/osx-x86_64)     protoc_sha256="sha256-1Y/NQTqe1FgoPVQCPkCf1c92faTtIl0f+v/YPPJ2T1M=" ;;
  34.0/osx-aarch_64)   protoc_sha256="sha256-PvNRh6PIrtge5X55Iifkg+VY+lbJP85SXlab/1V5TBo=" ;;
  *) echo "proto_toolchain.sh: unsupported protoc release $PROTOC_VERSION" >&2; exit 1 ;;
esac

cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/modal-go-proto"
TOOLS_BIN="$cache_dir/bin"
mkdir -p "$TOOLS_BIN"

# protoc: download and unpack the pinned release once, verifying the checksum.
# The archive bundles the well-known-type protos under include/, which protoc
# resolves automatically relative to its own binary.
PROTOC="$cache_dir/protoc-$PROTOC_VERSION/bin/protoc"
if [ ! -x "$PROTOC" ]; then
  echo "Downloading protoc $PROTOC_VERSION ($protoc_plat)..."
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  url="https://github.com/protocolbuffers/protobuf/releases/download/v$PROTOC_VERSION/protoc-$PROTOC_VERSION-$protoc_plat.zip"
  curl -fsSL -o "$tmp/protoc.zip" "$url"
  got="sha256-$(openssl dgst -sha256 -binary "$tmp/protoc.zip" | base64)"
  if [ "$got" != "$protoc_sha256" ]; then
    echo "proto_toolchain.sh: protoc checksum mismatch: got $got, want $protoc_sha256" >&2
    exit 1
  fi
  # Unpack beside the final location and rename into place, so concurrent
  # callers never see (or clobber) a partially extracted tree.
  protoc_dir="$cache_dir/protoc-$PROTOC_VERSION"
  staged="$(mktemp -d "$cache_dir/.protoc-$PROTOC_VERSION.XXXXXX")"
  trap 'rm -rf "$tmp" "$staged"' EXIT
  unzip -oq "$tmp/protoc.zip" -d "$staged"
  chmod 755 "$staged"
  if [ -e "$protoc_dir" ] && [ ! -x "$PROTOC" ]; then
    rm -rf "$protoc_dir"
  fi
  # If another caller renamed its copy into place first, this nests ours
  # inside it instead; discard that copy below.
  mv "$staged" "$protoc_dir" 2>/dev/null || true
  rm -rf "${protoc_dir:?}/$(basename "$staged")"
  rm -rf "$tmp" "$staged"
  trap - EXIT
fi

# Plugins: install the pinned versions into the cache via `go install`. Reuse an
# already-installed binary only when it reports the expected version.
install_plugin() {
  bin="$1" pkg="$2" version="$3" want="$4"
  have=""
  if [ -x "$TOOLS_BIN/$bin" ]; then
    have="$("$TOOLS_BIN/$bin" --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
  fi
  if [ "$have" != "$want" ]; then
    echo "Installing $bin $version..."
    GOBIN="$TOOLS_BIN" go install "$pkg@$version"
  fi
}
install_plugin protoc-gen-go google.golang.org/protobuf/cmd/protoc-gen-go "$PROTOC_GEN_GO_VERSION" "${PROTOC_GEN_GO_VERSION#v}"
install_plugin protoc-gen-go-grpc google.golang.org/grpc/cmd/protoc-gen-go-grpc "$PROTOC_GEN_GO_GRPC_VERSION" "${PROTOC_GEN_GO_GRPC_VERSION#v}"
