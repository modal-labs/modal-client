package test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/emptypb"
	"google.golang.org/protobuf/types/known/timestamppb"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
)

const (
	validV1SandboxID = "sb-nGEijt9WbBMlGrsPH9FOaC"
	validV2SandboxID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
)

func TestCreateOneSandbox(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// The readiness probe gives the test something to wait on, so that
	// terminating the Sandbox does not race with its startup.
	probe, err := modal.NewExecProbe([]string{"true"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{ReadinessProbe: probe})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).ShouldNot(gomega.BeEmpty())
	g.Expect(sb.WaitUntilReady(ctx, time.Minute, nil)).Should(gomega.Succeed())

	exitcode, err := sb.Terminate(ctx, &modal.SandboxTerminateParams{Wait: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitcode).To(gomega.Equal(137))
}

func TestCreateOneSandboxTerminateWaitWorks(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// The readiness probe gives the test something to wait on, so that
	// terminating the Sandbox does not race with its startup.
	probe, err := modal.NewExecProbe([]string{"true"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{ReadinessProbe: probe})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).ShouldNot(gomega.BeEmpty())
	g.Expect(sb.WaitUntilReady(ctx, time.Minute, nil)).Should(gomega.Succeed())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitcode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitcode).To(gomega.Equal(137))
}

func TestPassCatToStdin(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Command: []string{"cat"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	_, err = sb.Stdin.Write([]byte("this is input that should be mirrored by cat"))
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	err = sb.Stdin.Close()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("this is input that should be mirrored by cat"))
}

func TestIgnoreLargeStdout(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("python:3.13-alpine", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"python", "-c", `print("a" * 1_000_000)`}, &modal.SandboxExecParams{Stdout: modal.Ignore})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	buf, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(len(buf)).To(gomega.Equal(0)) // Stdout is ignored

	// Stdout should be consumed after cancel, without blocking the process.
	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxExecWaitSignal(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	// The shell kills itself with SIGKILL (9); wait() should return 128 + 9 = 137.
	p, err := sb.Exec(ctx, []string{"sh", "-c", "kill -9 $$"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(128 + 9))
}

func TestSandboxCreateOptions(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"echo", "hello, params"},
		Cloud:   "aws",
		Regions: []string{"us-east-1", "us-west-2"},
		Verbose: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)
	g.Expect(sb.SandboxID).Should(gomega.HavePrefix("sb-"))

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Cloud: "invalid-cloud",
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("InvalidArgument"))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Regions: []string{"invalid-region"},
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("InvalidArgument"))
}

func TestSandboxExecOptions(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"pwd"}, &modal.SandboxExecParams{
		Workdir: "/tmp",
		Timeout: 5 * time.Second,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("/tmp\n"))

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxWithVolume(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	volume, err := tc.Volumes.FromName(ctx, "libmodal-test-sandbox-volume", &modal.VolumeFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"echo", "volume test"},
		Volumes: map[string]*modal.Volume{
			"/mnt/test": volume,
		},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))
}

func TestSandboxWithReadOnlyVolume(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	volume, err := tc.Volumes.FromName(ctx, "libmodal-test-sandbox-volume", &modal.VolumeFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	trueVal := true
	readOnlyVolume := volume.WithMountOptions(&modal.VolumeMountOptionsParams{ReadOnly: &trueVal})

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sh", "-c", "echo 'test' > /mnt/test/test.txt"},
		Volumes: map[string]*modal.Volume{
			"/mnt/test": readOnlyVolume,
		},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(1))

	stderr, err := io.ReadAll(sb.Stderr)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(stderr)).Should(gomega.ContainSubstring("Read-only file system"))
}

func TestSandboxWithSubPathVolume(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	volume, err := tc.Volumes.Ephemeral(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer volume.CloseEphemeral()

	subPath := "/scoped"
	subPathVolume := volume.WithMountOptions(&modal.VolumeMountOptionsParams{SubPath: &subPath})

	// Write a marker file into the sub-path-mounted volume.
	writer, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sh", "-c", "echo subpath-works > /mnt/sub/marker.txt"},
		Volumes: map[string]*modal.Volume{
			"/mnt/sub": subPathVolume,
		},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, writer)

	exitCode, err := writer.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	// Mount the same volume at the root and verify the file landed under the sub-path.
	reader, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"cat", "/mnt/full/scoped/marker.txt"},
		Volumes: map[string]*modal.Volume{
			"/mnt/full": volume,
		},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, reader)

	exitCode, err = reader.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	stdout, err := io.ReadAll(reader.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(strings.TrimSpace(string(stdout))).Should(gomega.Equal("subpath-works"))
}

func TestSandboxReloadVolumes(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	volume, err := tc.Volumes.Ephemeral(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer volume.CloseEphemeral()

	ls := func(sb *modal.Sandbox) []string {
		p, err := sb.Exec(ctx, []string{"ls", "-1", "/volume"}, nil)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		out, err := io.ReadAll(p.Stdout)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		exitCode, err := p.Wait(ctx, nil)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(exitCode).Should(gomega.Equal(0))
		return strings.Fields(string(out))
	}

	sb1, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sleep", "120"},
		Volumes: map[string]*modal.Volume{"/volume": volume},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb1)

	sb2, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sleep", "120"},
		Volumes: map[string]*modal.Volume{"/volume": volume},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb2)

	g.Expect(ls(sb1)).Should(gomega.BeEmpty())
	g.Expect(ls(sb2)).Should(gomega.BeEmpty())

	// Touch a file from sb1.
	p, err := sb1.Exec(ctx, []string{"touch", "/volume/test.txt"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))
	g.Expect(ls(sb1)).Should(gomega.ConsistOf("test.txt"))
	g.Expect(ls(sb2)).Should(gomega.BeEmpty())

	// Reloading sb1 commits its write to the volume; sb2 is unaffected
	// until it reloads too. The reload is synchronous, so the committed
	// state is observable as soon as the call returns.
	err = sb1.ReloadVolumes(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(ls(sb1)).Should(gomega.ConsistOf("test.txt"))
	g.Expect(ls(sb2)).Should(gomega.BeEmpty())

	// sb2 sees the file only after it reloads.
	err = sb2.ReloadVolumes(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(ls(sb1)).Should(gomega.ConsistOf("test.txt"))
	g.Expect(ls(sb2)).Should(gomega.ConsistOf("test.txt"))
}

func TestSandboxWithTunnels(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:          []string{"cat"},
		EncryptedPorts:   []int{8443},
		UnencryptedPorts: []int{8080},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	g.Expect(sb.SandboxID).Should(gomega.HavePrefix("sb-"))

	tunnels, err := sb.Tunnels(ctx, 30*time.Second, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(tunnels).Should(gomega.HaveLen(2))

	// Test encrypted tunnel (port 8443)
	encryptedTunnel := tunnels[8443]
	g.Expect(encryptedTunnel.Host).Should(gomega.MatchRegexp(`\.modal\.host$`))
	g.Expect(encryptedTunnel.Port).Should(gomega.Equal(443))
	g.Expect(encryptedTunnel.URL()).Should(gomega.HavePrefix("https://"))

	host, port := encryptedTunnel.TLSSocket()
	g.Expect(host).Should(gomega.Equal(encryptedTunnel.Host))
	g.Expect(port).Should(gomega.Equal(encryptedTunnel.Port))

	// Test unencrypted tunnel (port 8080)
	unencryptedTunnel := tunnels[8080]
	g.Expect(unencryptedTunnel.UnencryptedHost).Should(gomega.MatchRegexp(`\.modal\.host$`))
	g.Expect(unencryptedTunnel.UnencryptedPort).Should(gomega.BeNumerically(">", 0))

	tcpHost, tcpPort, err := unencryptedTunnel.TCPSocket()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(tcpHost).Should(gomega.Equal(unencryptedTunnel.UnencryptedHost))
	g.Expect(tcpPort).Should(gomega.Equal(unencryptedTunnel.UnencryptedPort))
}

func TestCreateSandboxWithSecrets(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	secret, err := tc.Secrets.FromName(ctx, "libmodal-test-secret", &modal.SecretFromNameParams{RequiredKeys: []string{"c"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Secrets: []*modal.Secret{secret}, Command: []string{"printenv", "c"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("hello world\n"))
}

func TestSandboxPollAndReturnCode(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Command: []string{"cat"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	pollResult, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(pollResult).Should(gomega.BeNil())

	// Send input to make the cat command complete
	_, err = sb.Stdin.Write([]byte("hello, Sandbox"))
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	err = sb.Stdin.Close()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	waitResult, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(waitResult).To(gomega.Equal(0))

	pollResult, err = sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(pollResult).ShouldNot(gomega.BeNil())
	g.Expect(*pollResult).To(gomega.Equal(0))
}

func TestSandboxPollAfterFailure(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sh", "-c", "exit 42"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	waitResult, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(waitResult).To(gomega.Equal(42))

	pollResult, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(pollResult).ShouldNot(gomega.BeNil())
	g.Expect(*pollResult).To(gomega.Equal(42))
}

func TestCreateSandboxWithNetworkAccessParams(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:               []string{"echo", "hello, network access"},
		BlockNetwork:          false,
		OutboundCIDRAllowlist: &modal.Allowlist{Entries: []string{"10.0.0.0/8", "192.168.0.0/16"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	g.Expect(sb).ShouldNot(gomega.BeNil())
	g.Expect(sb.SandboxID).Should(gomega.HavePrefix("sb-"))

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		BlockNetwork:          false,
		OutboundCIDRAllowlist: &modal.Allowlist{Entries: []string{"not-an-ip/8"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("Invalid CIDR (outbound IPv4): not-an-ip/8"))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		BlockNetwork:          true,
		OutboundCIDRAllowlist: &modal.Allowlist{Entries: []string{"10.0.0.0/8"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("OutboundCIDRAllowlist cannot be used when BlockNetwork is enabled"))

}

func TestCreateSandboxWithDomainAllowlist(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// Domain-only allowlist.
	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:                 []string{"echo", "hello, domain allowlist"},
		OutboundDomainAllowlist: &modal.Allowlist{Entries: []string{"example.com", "*.github.com"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	g.Expect(sb).ShouldNot(gomega.BeNil())
	g.Expect(sb.SandboxID).Should(gomega.HavePrefix("sb-"))

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	// Domain + CIDR combined.
	sb2, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:                 []string{"echo", "hello, domain+cidr"},
		OutboundDomainAllowlist: &modal.Allowlist{Entries: []string{"api.example.com"}}, //nolint:staticcheck // tests the deprecated field
		OutboundCIDRAllowlist:   &modal.Allowlist{Entries: []string{"10.0.0.0/8"}},      //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb2)

	exitCode2, err := sb2.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode2).Should(gomega.Equal(0))

	// Cannot combine with BlockNetwork.
	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		BlockNetwork:            true,
		OutboundDomainAllowlist: &modal.Allowlist{Entries: []string{"example.com"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("OutboundDomainAllowlist cannot be used when BlockNetwork is enabled"))

	// Invalid domain triggers server-side validation error.
	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		OutboundDomainAllowlist: &modal.Allowlist{Entries: []string{"not a valid domain!"}}, //nolint:staticcheck // tests the deprecated field
	})
	g.Expect(err).Should(gomega.HaveOccurred())
}

func TestSandboxExecSecret(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	secret, err := tc.Secrets.FromName(ctx, "libmodal-test-secret", &modal.SecretFromNameParams{RequiredKeys: []string{"c"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	secret2, err := tc.Secrets.FromMap(ctx, map[string]string{"d": "3"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	p, err := sb.Exec(ctx, []string{"printenv", "c", "d"}, &modal.SandboxExecParams{Secrets: []*modal.Secret{secret, secret2}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	buf, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(buf)).Should(gomega.Equal("hello world\n3\n"))
}

func TestSandboxModalIdentityTokenUnsetByDefault(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sh", "-c", "echo ${MODAL_IDENTITY_TOKEN:-UNSET}"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(strings.TrimSpace(string(output))).To(gomega.Equal("UNSET"))

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxIncludeOidcIdentityTokenSetsModalIdentityTokenEnv(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:                  []string{"sh", "-c", "echo ${MODAL_IDENTITY_TOKEN:-UNSET}"},
		IncludeOidcIdentityToken: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	token := strings.TrimSpace(string(output))
	g.Expect(token).NotTo(gomega.Equal("UNSET"))
	g.Expect(token).NotTo(gomega.BeEmpty())

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxFromId(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	g.Expect(sb.SandboxID).ShouldNot(gomega.BeEmpty())

	sbFromID, err := tc.Sandboxes.FromID(ctx, sb.SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbFromID)

	g.Expect(sbFromID.SandboxID).Should(gomega.Equal(sb.SandboxID))
}

func TestSandboxWithWorkdir(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"pwd"},
		Workdir: "/tmp",
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("/tmp\n"))

	exitCode, err := sb.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Workdir: "relative/path",
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("workdir must be an absolute path"))
}

func listSandboxIDs(ctx context.Context, tc *modal.Client, params *modal.SandboxListParams) ([]string, error) {
	it, err := tc.Sandboxes.List(ctx, params)
	if err != nil {
		return nil, err
	}
	var ids []string
	for s, err := range it {
		if err != nil {
			return nil, err
		}
		ids = append(ids, s.SandboxID)
	}
	return ids, nil
}

// Tag reads and tag-filtered lists may briefly return the tags from before a
// SetTags call, so reads that follow one poll until they see it.
const (
	tagReadTimeout = 10 * time.Second
	tagReadPolling = 100 * time.Millisecond
)

func TestSandboxSetTagsAndList(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	tags := map[string]string{"test-key": fmt.Sprintf("%d", rand.Int())}
	params := &modal.SandboxListParams{AppID: app.AppID, Tags: tags}

	g.Expect(listSandboxIDs(ctx, tc, params)).To(gomega.BeEmpty())

	err = sb.SetTags(ctx, tags, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Eventually(func() ([]string, error) { return listSandboxIDs(ctx, tc, params) }).
		WithTimeout(tagReadTimeout).WithPolling(tagReadPolling).
		Should(gomega.Equal([]string{sb.SandboxID}))
}

func TestSandboxTags(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	retrievedTagsBefore, err := sb.GetTags(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(retrievedTagsBefore).To(gomega.Equal(map[string]string{}))

	tagA := fmt.Sprintf("%d", rand.Int())
	tagB := fmt.Sprintf("%d", rand.Int())
	tagC := fmt.Sprintf("%d", rand.Int())

	err = sb.SetTags(ctx, map[string]string{"key-a": tagA, "key-b": tagB, "key-c": tagC}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Eventually(func() (map[string]string, error) { return sb.GetTags(ctx, nil) }).
		WithTimeout(tagReadTimeout).WithPolling(tagReadPolling).
		Should(gomega.Equal(map[string]string{"key-a": tagA, "key-b": tagB, "key-c": tagC}))

	for _, tags := range []map[string]string{
		{"key-a": tagA},
		{"key-a": tagA, "key-b": tagB},
	} {
		params := &modal.SandboxListParams{AppID: app.AppID, Tags: tags}
		g.Eventually(func() ([]string, error) { return listSandboxIDs(ctx, tc, params) }).
			WithTimeout(tagReadTimeout).WithPolling(tagReadPolling).
			Should(gomega.Equal([]string{sb.SandboxID}), "tags %v", tags)
	}

	params := &modal.SandboxListParams{AppID: app.AppID, Tags: map[string]string{"key-a": tagA, "key-b": tagB, "key-d": "not-set"}}
	g.Expect(listSandboxIDs(ctx, tc, params)).To(gomega.BeEmpty())
}

func TestSandboxListByAppId(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	count := 0
	it, err := tc.Sandboxes.List(ctx, &modal.SandboxListParams{AppID: app.AppID})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	for s, err := range it {
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(s.SandboxID).Should(gomega.HavePrefix("sb-"))
		count++
		if count >= 1 {
			break
		}
	}
	g.Expect(count).ToNot(gomega.Equal(0))
}

func TestSandboxV2ListMock(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	persistentID := "sx-" + strings.Repeat("1", 25)
	grpcmock.HandleUnary(mock, "SandboxListPage",
		func(req *pb.SandboxListPageRequest) (*pb.SandboxListPageResponse, error) {
			g.Expect(req.GetAppId()).To(gomega.Equal("ap-1234"))
			g.Expect(req.GetPageToken()).To(gomega.BeEmpty())
			return pb.SandboxListPageResponse_builder{
				Sandboxes: []*pb.SandboxEntry{
					pb.SandboxEntry_builder{Sandbox: pb.SandboxInfo_builder{Id: validV2SandboxID}.Build()}.Build(),
				},
				NextPageToken: "page-2",
			}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxListPage",
		func(req *pb.SandboxListPageRequest) (*pb.SandboxListPageResponse, error) {
			g.Expect(req.GetAppId()).To(gomega.Equal("ap-1234"))
			g.Expect(req.GetPageToken()).To(gomega.Equal("page-2"))
			return pb.SandboxListPageResponse_builder{
				Sandboxes: []*pb.SandboxEntry{
					pb.SandboxEntry_builder{SxSandbox: pb.SxSandboxInfo_builder{SxId: persistentID}.Build()}.Build(),
				},
			}.Build(), nil
		})

	it, err := mock.Sandboxes.List(ctx, &modal.SandboxListParams{AppID: "ap-1234"})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	var ids []string
	for s, err := range it {
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		ids = append(ids, s.SandboxID)
	}
	g.Expect(ids).To(gomega.Equal([]string{validV2SandboxID, persistentID}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func handleSandboxGetStatus(g *gomega.WithT, mock *grpcmock.MockClient, sandboxID string, status *pb.SandboxStatus) {
	grpcmock.HandleUnary(mock, "SandboxGetStatus",
		func(req *pb.SandboxGetStatusRequest) (*pb.SandboxGetStatusResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			return pb.SandboxGetStatusResponse_builder{Status: status}.Build(), nil
		})
}

func TestSandboxStatusMock(t *testing.T) {
	t.Parallel()

	for _, sandboxID := range []string{validV1SandboxID, validV2SandboxID} {
		t.Run(sandboxID, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			ctx := t.Context()
			mock := newGRPCMockClient(t)

			handleSandboxGetStatus(g, mock, sandboxID, pb.SandboxStatus_builder{
				State:     pb.SandboxStatus_STATE_READY,
				StateStr:  "ready",
				Since:     timestamppb.New(time.Unix(1_700_000_000, 0)),
				IsRunning: true,
			}.Build())
			handleSandboxGetStatus(g, mock, sandboxID, pb.SandboxStatus_builder{
				State:                pb.SandboxStatus_STATE_TERMINATED,
				StateStr:             "terminated",
				TerminationReason:    pb.SandboxStatus_TERMINATION_REASON_FAILED,
				TerminationReasonStr: "failed",
				ExitCode:             proto.Int32(3),
				Message:              proto.String("boom"),
				Since:                timestamppb.New(time.Unix(1_700_000_100, 0)),
				TerminatedWithError:  proto.Bool(true),
			}.Build())

			sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())

			st, err := sb.Status(ctx, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			g.Expect(st.State).To(gomega.Equal(modal.SandboxStateReady))
			g.Expect(st.StateName).To(gomega.Equal("ready"))
			g.Expect(st.IsRunning).To(gomega.BeTrue())
			g.Expect(st.TerminationReason).To(gomega.BeEmpty())
			g.Expect(st.TerminationReasonName).To(gomega.BeEmpty())
			g.Expect(st.ExitCode).To(gomega.BeNil())
			g.Expect(st.Deadline).To(gomega.BeNil())
			g.Expect(st.TerminatedWithError).To(gomega.BeNil())
			g.Expect(st.Since).To(gomega.BeTemporally("==", time.Unix(1_700_000_000, 0)))

			st, err = sb.Status(ctx, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			g.Expect(st.State).To(gomega.Equal(modal.SandboxStateTerminated))
			g.Expect(st.StateName).To(gomega.Equal("terminated"))
			g.Expect(st.TerminationReason).To(gomega.Equal(modal.SandboxTerminationReasonFailed))
			g.Expect(st.TerminationReasonName).To(gomega.Equal("failed"))
			g.Expect(st.ExitCode).To(gomega.HaveValue(gomega.Equal(3)))
			g.Expect(st.Message).To(gomega.Equal("boom"))
			g.Expect(st.TerminatedWithError).To(gomega.HaveValue(gomega.BeTrue()))

			// A terminal status never changes, so it isn't requested again.
			again, err := sb.Status(ctx, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			g.Expect(again).To(gomega.Equal(st))
			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestSandboxStatusTerminatingMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleSandboxGetStatus(g, mock, validV2SandboxID, pb.SandboxStatus_builder{
		State:     pb.SandboxStatus_STATE_TERMINATING,
		StateStr:  "terminating",
		Since:     timestamppb.New(time.Unix(1_700_000_000, 0)),
		Deadline:  timestamppb.New(time.Unix(1_700_000_030, 0)),
		IsRunning: true,
	}.Build())

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	st, err := sb.Status(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(st.State).To(gomega.Equal(modal.SandboxStateTerminating))
	// The reason a Sandbox is terminating may not be reported yet.
	g.Expect(st.TerminationReason).To(gomega.Equal(modal.SandboxTerminationReasonUnknown))
	g.Expect(st.TerminationReasonName).To(gomega.Equal("unknown"))
	g.Expect(st.Deadline).To(gomega.HaveValue(gomega.BeTemporally("==", time.Unix(1_700_000_030, 0))))
	g.Expect(st.TerminatedWithError).To(gomega.BeNil())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxStatusTerminatedForUnknownReasonMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleSandboxGetStatus(g, mock, validV2SandboxID, pb.SandboxStatus_builder{
		State:               pb.SandboxStatus_STATE_TERMINATED,
		StateStr:            "terminated",
		TerminationReason:   pb.SandboxStatus_TERMINATION_REASON_UNSPECIFIED,
		Since:               timestamppb.New(time.Unix(1_700_000_000, 0)),
		TerminatedWithError: proto.Bool(true),
	}.Build())

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	st, err := sb.Status(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(st.TerminationReason).To(gomega.Equal(modal.SandboxTerminationReasonUnknown))
	g.Expect(st.TerminationReasonName).To(gomega.Equal("unknown"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxStatusValuesNewerThanSDKMock(t *testing.T) {
	t.Parallel()

	// Enum values a later version of the API may add, which this SDK doesn't know.
	const newerState = pb.SandboxStatus_State(1000)
	const newerReason = pb.SandboxStatus_TerminationReason(1000)

	cases := []struct {
		name            string
		stateFallbacks  []pb.SandboxStatus_State
		reasonFallbacks []pb.SandboxStatus_TerminationReason
		wantState       modal.SandboxState
		wantReason      modal.SandboxTerminationReason
		wantReasonName  string
	}{
		{
			name:            "known fallbacks",
			stateFallbacks:  []pb.SandboxStatus_State{newerState + 1, pb.SandboxStatus_STATE_TERMINATED},
			reasonFallbacks: []pb.SandboxStatus_TerminationReason{pb.SandboxStatus_TERMINATION_REASON_PREEMPTED},
			wantState:       modal.SandboxStateTerminated,
			wantReason:      modal.SandboxTerminationReasonPreempted,
			wantReasonName:  "evicted",
		},
		{
			name:           "no known reason fallback",
			stateFallbacks: []pb.SandboxStatus_State{pb.SandboxStatus_STATE_TERMINATED},
			wantState:      modal.SandboxStateTerminated,
			wantReason:     modal.SandboxTerminationReasonUnknown,
			wantReasonName: "evicted",
		},
		{
			// A termination reason is only reported for a state known to be terminating or terminated.
			name:      "no known state fallback",
			wantState: modal.SandboxStateUnknown,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			ctx := t.Context()
			mock := newGRPCMockClient(t)

			handleSandboxGetStatus(g, mock, validV2SandboxID, pb.SandboxStatus_builder{
				State:                      newerState,
				StateStr:                   "hibernated",
				StateFallbacks:             tc.stateFallbacks,
				TerminationReason:          newerReason,
				TerminationReasonStr:       "evicted",
				TerminationReasonFallbacks: tc.reasonFallbacks,
				Since:                      timestamppb.New(time.Unix(1_700_000_000, 0)),
				TerminatedWithError:        proto.Bool(true),
			}.Build())

			sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())

			st, err := sb.Status(ctx, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			g.Expect(st.State).To(gomega.Equal(tc.wantState))
			g.Expect(st.TerminationReason).To(gomega.Equal(tc.wantReason))
			// The names hold the values as reported, so they can be displayed even if they're unknown.
			g.Expect(st.StateName).To(gomega.Equal("hibernated"))
			g.Expect(st.TerminationReasonName).To(gomega.Equal(tc.wantReasonName))
			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestSandboxStatusAllowedAfterDetachedMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleSandboxGetStatus(g, mock, validV2SandboxID, pb.SandboxStatus_builder{
		State:     pb.SandboxStatus_STATE_READY,
		StateStr:  "ready",
		IsRunning: true,
	}.Build())

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.Detach()).ShouldNot(gomega.HaveOccurred())

	st, err := sb.Status(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(st.State).To(gomega.Equal(modal.SandboxStateReady))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRoutesV1Mock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshot",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV1SandboxID))
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(0)))
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	image, err := sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRoutesV2Mock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV2SandboxID))
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(0)))
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	image, err := sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotPollsUntilReadyMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(10)))
			return pb.SandboxGetExitSnapshotResponse_builder{
				Pending: &pb.SandboxGetExitSnapshotResponse_Pending{},
			}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := sb.ExperimentalGetExitSnapshot(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotImmediateCheckTimesOutMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(0)))
			return pb.SandboxGetExitSnapshotResponse_builder{
				Pending: &pb.SandboxGetExitSnapshotResponse_Pending{},
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.TimeoutError{}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotCreationErrorMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return pb.SandboxGetExitSnapshotResponse_builder{
				Error: pb.SandboxGetExitSnapshotResponse_Error_builder{
					ErrorCode: pb.SandboxGetExitSnapshotResponse_ERROR_CODE_TIMEOUT,
					Message:   "no exit snapshot",
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.MatchError(modal.SnapshotCreationError{Exception: "no exit snapshot"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotAllowedAfterDetachedMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV2SandboxID))
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.Detach()).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	image, err := sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRepeatsLongPollsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	for range 3 {
		grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
			func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
				g.Expect(req.GetTimeout()).To(gomega.BeNumerically(">", 9))
				g.Expect(req.GetTimeout()).To(gomega.BeNumerically("<=", 10))
				return pb.SandboxGetExitSnapshotResponse_builder{
					Pending: &pb.SandboxGetExitSnapshotResponse_Pending{},
				}.Build(), nil
			})
	}
	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := 30 * time.Second
	image, err := sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotAggregateTimeoutMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	for range 3 {
		grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
			func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
				g.Expect(req.GetTimeout()).To(gomega.BeNumerically(">=", 0))
				g.Expect(req.GetTimeout()).To(gomega.BeNumerically("<=", 0.05))
				time.Sleep(time.Duration(float64(req.GetTimeout()) * float64(time.Second)))
				return pb.SandboxGetExitSnapshotResponse_builder{
					Pending: &pb.SandboxGetExitSnapshotResponse_Pending{},
				}.Build(), nil
			})
	}

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := 50 * time.Millisecond
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.TimeoutError{}))
}

func TestSandboxGetExitSnapshotNotEnabledMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return nil, status.Error(codes.InvalidArgument, "Exit snapshot is not enabled for this sandbox")
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.MatchError(modal.InvalidError{Exception: "Exit snapshot is not enabled for this sandbox"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotNotFoundMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return nil, status.Error(codes.NotFound, "Sandbox not found")
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.MatchError(modal.NotFoundError{Exception: "Sandbox not found"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotInternalErrorMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return pb.SandboxGetExitSnapshotResponse_builder{
				Error: pb.SandboxGetExitSnapshotResponse_Error_builder{
					ErrorCode: pb.SandboxGetExitSnapshotResponse_ERROR_CODE_INTERNAL,
					Message:   "malformed snapshot result",
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := time.Duration(0)
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.MatchError(modal.ExecutionError{Exception: "malformed snapshot result"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRejectsNegativeTimeoutMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	timeout := -time.Second
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotAbsorbsTransientPollFailuresMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	for _, code := range []codes.Code{codes.Unavailable, codes.Internal} {
		grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
			func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
				return nil, status.Error(code, "server hiccup")
			})
	}
	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return pb.SandboxGetExitSnapshotResponse_builder{
				Success: pb.SandboxGetExitSnapshotResponse_Success_builder{ImageId: "im-exit-snapshot-123"}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := sb.ExperimentalGetExitSnapshot(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
	// Transient failures below the consecutive limit are absorbed by re-polling.
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRaisesAfterRepeatedPollFailuresMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	for range 3 {
		grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
			func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
				return nil, status.Error(codes.Unavailable, "server restarting")
			})
	}

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = sb.ExperimentalGetExitSnapshot(ctx, nil)
	g.Expect(status.Code(err)).To(gomega.Equal(codes.Unavailable))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotPollFailureAfterDeadlineIsTimeoutMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	for range 2 {
		grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
			func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
				return nil, status.Error(codes.Unavailable, "server restarting")
			})
	}

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	// Once the caller's own budget is gone, a failed poll is a caller timeout.
	timeout := 50 * time.Millisecond
	_, err = sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.TimeoutError{}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetExitSnapshotRateLimitWithoutPolicyMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetExitSnapshotV2",
		func(req *pb.SandboxGetExitSnapshotRequest) (*pb.SandboxGetExitSnapshotResponse, error) {
			return nil, status.Error(codes.ResourceExhausted, "rate limit exceeded")
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = sb.ExperimentalGetExitSnapshot(ctx, nil)
	g.Expect(status.Code(err)).To(gomega.Equal(codes.ResourceExhausted))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxV2ListEnvironmentScoped(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	// Without an AppID the query is environment-scoped.
	grpcmock.HandleUnary(mock, "SandboxListV2",
		func(req *pb.SandboxListRequest) (*pb.SandboxListResponse, error) {
			g.Expect(req.GetAppId()).To(gomega.BeEmpty())
			g.Expect(req.GetEnvironmentName()).To(gomega.Equal("my-env"))
			return pb.SandboxListResponse_builder{
				Sandboxes: []*pb.SandboxInfo{
					pb.SandboxInfo_builder{Id: validV2SandboxID, CreatedAt: 100}.Build(),
				},
			}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxListV2",
		func(req *pb.SandboxListRequest) (*pb.SandboxListResponse, error) {
			return pb.SandboxListResponse_builder{}.Build(), nil
		})

	it, err := mock.Sandboxes.List(ctx, &modal.SandboxListParams{Environment: "my-env"})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	var ids []string
	for s, err := range it {
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		ids = append(ids, s.SandboxID)
	}
	g.Expect(ids).To(gomega.Equal([]string{validV2SandboxID}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestNamedSandbox(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sandboxName := fmt.Sprintf("test-sandbox-%d", rand.Int())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Name:    sandboxName,
		Command: []string{"sleep", "60"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)
	g.Expect(sb.SandboxID).ShouldNot(gomega.BeEmpty())

	sb1FromName, err := tc.Sandboxes.FromName(ctx, "libmodal-test", sandboxName, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb1FromName.SandboxID).To(gomega.Equal(sb.SandboxID))

	sb2FromName, err := tc.Sandboxes.FromName(ctx, "libmodal-test", sandboxName, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb2FromName.SandboxID).To(gomega.Equal(sb1FromName.SandboxID))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Name:    sandboxName,
		Command: []string{"sleep", "60"},
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(errors.As(err, &modal.AlreadyExistsError{})).To(gomega.BeTrue(), "expected AlreadyExistsError, got %T: %v", err, err)
}

func TestNamedSandboxNotFound(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	_, err := tc.Sandboxes.FromName(ctx, "libmodal-test", "non-existent-sandbox", nil)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("not found"))
}

func TestConnectToken(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("python:3.12-alpine", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	creds, err := sb.CreateConnectToken(ctx, &modal.SandboxCreateConnectTokenParams{UserMetadata: "abc"})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(creds.Token).ShouldNot(gomega.BeEmpty())
	g.Expect(creds.URL).ShouldNot(gomega.BeEmpty())
}

func TestCreateConnectTokenSendsPort(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxCreateConnectToken",
		func(req *pb.SandboxCreateConnectTokenRequest) (*pb.SandboxCreateConnectTokenResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV1SandboxID))
			g.Expect(req.HasPort()).To(gomega.BeTrue())
			g.Expect(req.GetPort()).To(gomega.Equal(uint32(9000)))
			return pb.SandboxCreateConnectTokenResponse_builder{
				Token: "token-9000",
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	creds, err := sb.CreateConnectToken(ctx, &modal.SandboxCreateConnectTokenParams{Port: 9000})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(creds.Token).To(gomega.Equal("token-9000"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestCreateConnectTokenDefaultsTo8080(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxCreateConnectToken",
		func(req *pb.SandboxCreateConnectTokenRequest) (*pb.SandboxCreateConnectTokenResponse, error) {
			g.Expect(req.HasPort()).To(gomega.BeTrue())
			g.Expect(req.GetPort()).To(gomega.Equal(uint32(8080)))
			return pb.SandboxCreateConnectTokenResponse_builder{
				Token: "token",
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	creds, err := sb.CreateConnectToken(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(creds.Token).To(gomega.Equal("token"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestCreateConnectTokenV2RoutesToV2RPC(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxCreateConnectTokenV2",
		func(req *pb.SandboxCreateConnectTokenRequest) (*pb.SandboxCreateConnectTokenResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV2SandboxID))
			g.Expect(req.GetUserMetadata()).To(gomega.Equal("abc"))
			g.Expect(req.HasPort()).To(gomega.BeTrue())
			g.Expect(req.GetPort()).To(gomega.Equal(uint32(9000)))
			return pb.SandboxCreateConnectTokenResponse_builder{
				Url:   "https://sandbox.modal.host/connect/v2",
				Token: "v2token-9000",
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	creds, err := sb.CreateConnectToken(ctx, &modal.SandboxCreateConnectTokenParams{UserMetadata: "abc", Port: 9000})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(creds.URL).To(gomega.Equal("https://sandbox.modal.host/connect/v2"))
	g.Expect(creds.Token).To(gomega.Equal("v2token-9000"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestCreateConnectTokenRejectsInvalidPort(t *testing.T) {
	t.Parallel()

	for _, sandboxID := range []string{validV1SandboxID, validV2SandboxID} {
		for _, port := range []int{-1, 65536} {
			t.Run(fmt.Sprintf("sandbox=%s/port=%d", sandboxID, port), func(t *testing.T) {
				t.Parallel()
				g := gomega.NewWithT(t)
				ctx := t.Context()
				mock := newGRPCMockClient(t)

				sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
				g.Expect(err).ShouldNot(gomega.HaveOccurred())

				_, err = sb.CreateConnectToken(ctx, &modal.SandboxCreateConnectTokenParams{Port: port})
				g.Expect(err).Should(gomega.HaveOccurred())
				g.Expect(err.Error()).To(gomega.ContainSubstring("expects Port in [1, 65535]"))

				g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
			})
		}
	}
}

func TestSandboxInvalidTimeouts(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Timeout: -1 * time.Second})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("must be non-negative"))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Timeout: 1500 * time.Millisecond})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("whole number of seconds"))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{IdleTimeout: -2 * time.Second})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("must be non-negative"))

	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{IdleTimeout: 2500 * time.Millisecond})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("whole number of seconds"))

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	_, err = sb.Exec(ctx, []string{"echo", "test"}, &modal.SandboxExecParams{Timeout: -5 * time.Second})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("must be non-negative"))

	_, err = sb.Exec(ctx, []string{"echo", "test"}, &modal.SandboxExecParams{Timeout: 3500 * time.Millisecond})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("whole number of seconds"))
}

func TestSandboxExperimentalDocker(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// With experimental option should include /var/lib/docker
	options := map[string]any{"enable_docker": true}
	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{ExperimentalOptions: options})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"test", "-d", "/var/lib/docker"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(0))

	// Without experimental option should **not** include /var/lib/docker
	sbDefault, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbDefault)
	p, err = sbDefault.Exec(ctx, []string{"test", "-d", "/var/lib/docker"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err = p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).Should(gomega.Equal(1))
}

func TestSandboxExperimentalDockerNotBool(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	options := map[string]any{"enable_docker": 42}
	_, err = tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{ExperimentalOptions: options})
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("must be a bool or string"))
}

func TestSandboxExperimentalDockerMock(t *testing.T) {
	// Unset `MODAL_IMAGE_BUILDER_VERSION` so that this test uses the image builder version from `EnvironmentGetOrCreate`.
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "")
	g := gomega.NewWithT(t)

	options := map[string]any{"enable_docker": true}
	expectedOptions := map[string]string{"enable_docker": "true"}
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetDefinition().GetExperimentalOptionsV2()).Should(gomega.Equal(expectedOptions))
			return pb.SandboxCreateV2Response_builder{
				SandboxId: validV2SandboxID,
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "AppGetOrCreate",
		func(req *pb.AppGetOrCreateRequest) (*pb.AppGetOrCreateResponse, error) {
			return pb.AppGetOrCreateResponse_builder{
				AppId: "ap-1234",
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-123",
				Result: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_SUCCESS,
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-test",
				Metadata: pb.EnvironmentMetadata_builder{
					Name: "test",
					Settings: pb.EnvironmentSettings_builder{
						ImageBuilderVersion: "2025.06",
					}.Build(),
				}.Build(),
			}.Build(), nil
		},
	)

	ctx := t.Context()
	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := mock.Images.FromRegistry("alpine:3.21", nil)
	sb, err := mock.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{ExperimentalOptions: options})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(sb.SandboxID).Should(gomega.Equal(validV2SandboxID))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestV2CreateCachesEncryptedOnlyTunnels(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "AppGetOrCreate",
		func(req *pb.AppGetOrCreateRequest) (*pb.AppGetOrCreateResponse, error) {
			return pb.AppGetOrCreateResponse_builder{AppId: "ap-1234"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-123",
				Result: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_SUCCESS,
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-test",
				Metadata: pb.EnvironmentMetadata_builder{
					Name: "test",
					Settings: pb.EnvironmentSettings_builder{
						ImageBuilderVersion: "2025.06",
					}.Build(),
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetDefinition().GetOpenPorts().GetPorts()).To(gomega.HaveLen(1))
			return pb.SandboxCreateV2Response_builder{
				SandboxId: validV2SandboxID,
				TaskId:    "ta-v2-123",
				Tunnels: []*pb.TunnelData{
					pb.TunnelData_builder{
						Host:          "sb-v2-123-8080.modal.host",
						Port:          443,
						ContainerPort: 8080,
					}.Build(),
				},
			}.Build(), nil
		},
	)

	ctx := t.Context()
	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	image := mock.Images.FromRegistry("alpine:3.21", nil)

	sb, err := mock.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		EncryptedPorts: []int{8080},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	tunnels, err := sb.Tunnels(ctx, 5*time.Second, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(tunnels).To(gomega.HaveLen(1))
	g.Expect(tunnels[8080].Host).To(gomega.Equal("sb-v2-123-8080.modal.host"))
	g.Expect(tunnels[8080].Port).To(gomega.Equal(443))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestV2CreateFetchesUnencryptedTunnels(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "AppGetOrCreate",
		func(req *pb.AppGetOrCreateRequest) (*pb.AppGetOrCreateResponse, error) {
			return pb.AppGetOrCreateResponse_builder{AppId: "ap-1234"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-123",
				Result: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_SUCCESS,
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-test",
				Metadata: pb.EnvironmentMetadata_builder{
					Name: "test",
					Settings: pb.EnvironmentSettings_builder{
						ImageBuilderVersion: "2025.06",
					}.Build(),
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(
		mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetDefinition().GetOpenPorts().GetPorts()).To(gomega.HaveLen(2))
			return pb.SandboxCreateV2Response_builder{
				SandboxId: validV2SandboxID,
				TaskId:    "ta-v2-123",
				Tunnels: []*pb.TunnelData{
					pb.TunnelData_builder{
						Host:          "sb-v2-123-8080.modal.host",
						Port:          443,
						ContainerPort: 8080,
					}.Build(),
				},
			}.Build(), nil
		},
	)
	unencryptedHost := "r1.modal.host"
	unencryptedPort := uint32(39000)
	grpcmock.HandleUnary(
		mock, "SandboxGetTunnelsV2",
		func(req *pb.SandboxGetTunnelsRequest) (*pb.SandboxGetTunnelsResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(validV2SandboxID))
			return pb.SandboxGetTunnelsResponse_builder{
				Result: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_SUCCESS,
				}.Build(),
				Tunnels: []*pb.TunnelData{
					pb.TunnelData_builder{
						Host:          "sb-v2-123-8080.modal.host",
						Port:          443,
						ContainerPort: 8080,
					}.Build(),
					pb.TunnelData_builder{
						Host:            unencryptedHost,
						Port:            443,
						UnencryptedHost: &unencryptedHost,
						UnencryptedPort: &unencryptedPort,
						ContainerPort:   9000,
					}.Build(),
				},
			}.Build(), nil
		},
	)

	ctx := t.Context()
	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	image := mock.Images.FromRegistry("alpine:3.21", nil)

	sb, err := mock.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		EncryptedPorts:   []int{8080},
		UnencryptedPorts: []int{9000},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	// Unencrypted tunnels are missing from the create response. Tunnels()
	// fetches all of them.
	tunnels, err := sb.Tunnels(ctx, 5*time.Second, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(tunnels).To(gomega.HaveLen(2))
	g.Expect(tunnels[8080].Host).To(gomega.Equal("sb-v2-123-8080.modal.host"))
	g.Expect(tunnels[9000].UnencryptedHost).To(gomega.Equal("r1.modal.host"))
	g.Expect(tunnels[9000].UnencryptedPort).To(gomega.Equal(39000))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetTaskIdPolling(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetTaskId",
		func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
			return pb.SandboxGetTaskIdResponse_builder{}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxGetTaskId",
		func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
			taskID := "ta-123"
			return pb.SandboxGetTaskIdResponse_builder{
				TaskId: &taskID,
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = sb.Exec(ctx, []string{"echo", "hello"}, nil)
	g.Expect(err).Should(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxGetTaskIdTerminated(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SandboxGetTaskId",
		func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
			return pb.SandboxGetTaskIdResponse_builder{
				TaskResult: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_TERMINATED,
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = sb.Exec(ctx, []string{"echo", "hello"}, nil)
	var conflictErr modal.ConflictError
	g.Expect(errors.As(err, &conflictErr)).To(gomega.BeTrue(), "got %v", err)
	g.Expect(conflictErr.Exception).Should(gomega.ContainSubstring("already finished"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxFromIDRoutesV1(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	sandboxID := validV1SandboxID

	grpcmock.HandleUnary(mock, "SandboxWait",
		func(req *pb.SandboxWaitRequest) (*pb.SandboxWaitResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(0)))
			return pb.SandboxWaitResponse_builder{
				Result: pb.GenericResult_builder{
					Status:   pb.GenericResult_GENERIC_STATUS_SUCCESS,
					Exitcode: 0,
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).ShouldNot(gomega.BeNil())
	g.Expect(*exitCode).To(gomega.Equal(0))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxFromIDRoutesV2(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	sandboxID := validV2SandboxID

	grpcmock.HandleUnary(mock, "SandboxTerminateV2",
		func(req *pb.SandboxTerminateRequest) (*pb.SandboxTerminateResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			return pb.SandboxTerminateResponse_builder{}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxWaitV2",
		func(req *pb.SandboxWaitRequest) (*pb.SandboxWaitResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(10)))
			return pb.SandboxWaitResponse_builder{
				Result: pb.GenericResult_builder{
					Status: pb.GenericResult_GENERIC_STATUS_TERMINATED,
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := sb.Terminate(ctx, &modal.SandboxTerminateParams{Wait: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(137))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxExperimentalFromSnapshotDefaultsToV1(t *testing.T) {
	for _, resultStatus := range []pb.GenericResult_GenericStatus{
		pb.GenericResult_GENERIC_STATUS_UNSPECIFIED,
		pb.GenericResult_GENERIC_STATUS_SUCCESS,
		pb.GenericResult_GENERIC_STATUS_FAILURE,
	} {
		t.Run(resultStatus.String(), func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			const snapshotID = "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"
			grpcmock.HandleUnary(mock, "SandboxSnapshotGet", func(req *pb.SandboxSnapshotGetRequest) (*pb.SandboxSnapshotGetResponse, error) {
				g.Expect(req.GetSnapshotId()).To(gomega.Equal(snapshotID))
				return pb.SandboxSnapshotGetResponse_builder{SnapshotId: snapshotID}.Build(), nil
			})
			grpcmock.HandleUnary(mock, "SandboxRestore", func(req *pb.SandboxRestoreRequest) (*pb.SandboxRestoreResponse, error) {
				g.Expect(req.GetSnapshotId()).To(gomega.Equal(snapshotID))
				return pb.SandboxRestoreResponse_builder{SandboxId: validV1SandboxID}.Build(), nil
			})
			grpcmock.HandleUnary(mock, "SandboxGetTaskId", func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
				g.Expect(req.GetSandboxId()).To(gomega.Equal(validV1SandboxID))
				g.Expect(req.GetWaitUntilReady()).To(gomega.BeTrue())
				return pb.SandboxGetTaskIdResponse_builder{TaskResult: pb.GenericResult_builder{Status: resultStatus, Exception: "restore failed"}.Build()}.Build(), nil
			})
			snapshot, err := mock.SandboxSnapshots.FromID(t.Context(), snapshotID, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			sb, err := mock.Sandboxes.ExperimentalFromSnapshot(t.Context(), snapshot, nil)
			if resultStatus == pb.GenericResult_GENERIC_STATUS_FAILURE {
				var executionErr modal.ExecutionError
				g.Expect(errors.As(err, &executionErr)).To(gomega.BeTrue())
				g.Expect(executionErr.Exception).To(gomega.Equal("restore failed"))
			} else {
				g.Expect(err).ShouldNot(gomega.HaveOccurred())
				g.Expect(sb.SandboxID).To(gomega.Equal(validV1SandboxID))
			}
			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestSandboxExperimentalFromSnapshotRoutesV2(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	snapshotID := "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"
	sandboxID := validV2SandboxID

	grpcmock.HandleUnary(mock, "SandboxSnapshotGet",
		func(req *pb.SandboxSnapshotGetRequest) (*pb.SandboxSnapshotGetResponse, error) {
			g.Expect(req.GetSnapshotId()).To(gomega.Equal(snapshotID))
			return pb.SandboxSnapshotGetResponse_builder{
				SnapshotId:     snapshotID,
				HandleMetadata: pb.SandboxSnapshotHandleMetadata_builder{IsV2: true}.Build(),
			}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxRestoreV2",
		func(req *pb.SandboxRestoreV2Request) (*pb.SandboxRestoreV2Response, error) {
			g.Expect(req.GetSnapshotId()).To(gomega.Equal(snapshotID))
			return pb.SandboxRestoreV2Response_builder{
				SandboxId: sandboxID,
				TaskId:    "ta-restored-v2-123",
			}.Build(), nil
		})

	snapshot, err := mock.SandboxSnapshots.FromID(ctx, snapshotID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	sb, err := mock.Sandboxes.ExperimentalFromSnapshot(ctx, snapshot, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).To(gomega.Equal(sandboxID))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxV2FromNameRoutesV2(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	sandboxID := validV2SandboxID

	grpcmock.HandleUnary(mock, "SandboxGetByName",
		func(req *pb.SandboxGetByNameRequest) (*pb.SandboxGetByNameResponse, error) {
			g.Expect(req.GetName()).To(gomega.Equal("my-sandbox"))
			g.Expect(req.GetAppName()).To(gomega.Equal("libmodal-test"))
			return pb.SandboxGetByNameResponse_builder{
				Sandbox: pb.SandboxEntry_builder{Sandbox: pb.SandboxInfo_builder{Id: sandboxID}.Build()}.Build(),
			}.Build(), nil
		})
	// A subsequent lifecycle call routes through the V2 RPC, confirming the
	// returned Sandbox is marked V2.
	grpcmock.HandleUnary(mock, "SandboxTerminateV2",
		func(req *pb.SandboxTerminateRequest) (*pb.SandboxTerminateResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			return pb.SandboxTerminateResponse_builder{}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromName(ctx, "libmodal-test", "my-sandbox", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).To(gomega.Equal(sandboxID))

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxExperimentalSetName(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	sandboxID := validV2SandboxID

	grpcmock.HandleUnary(mock, "SandboxSetName",
		func(req *pb.SandboxSetNameRequest) (*pb.SandboxSetNameResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			g.Expect(req.GetName()).To(gomega.Equal("my-sandbox"))
			return pb.SandboxSetNameResponse_builder{}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	err = sb.ExperimentalSetName(ctx, "my-sandbox", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxExperimentalSetNameMapsGRPCErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name     string
		code     codes.Code
		expected error
	}{
		{"AlreadyExists", codes.AlreadyExists, modal.AlreadyExistsError{}},
		{"InvalidArgument", codes.InvalidArgument, modal.InvalidError{}},
		{"FailedPrecondition", codes.FailedPrecondition, modal.ConflictError{}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			ctx := t.Context()
			mock := newGRPCMockClient(t)

			grpcmock.HandleUnary(mock, "SandboxSetName",
				func(req *pb.SandboxSetNameRequest) (*pb.SandboxSetNameResponse, error) {
					return nil, status.Errorf(tc.code, "server rejected the name")
				})

			sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())

			err = sb.ExperimentalSetName(ctx, "my-sandbox", nil)
			g.Expect(err).To(gomega.BeAssignableToTypeOf(tc.expected))
			g.Expect(err.Error()).To(gomega.ContainSubstring("server rejected the name"))

			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestSandboxSetTagsMapsGRPCErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		sandboxID string
		rpc       string
		code      codes.Code
	}{
		{"V1/InvalidArgument", validV1SandboxID, "SandboxTagsSet", codes.InvalidArgument},
		{"V1/FailedPrecondition", validV1SandboxID, "SandboxTagsSet", codes.FailedPrecondition},
		{"V2/InvalidArgument", validV2SandboxID, "SandboxTagsSetV2", codes.InvalidArgument},
		{"V2/FailedPrecondition", validV2SandboxID, "SandboxTagsSetV2", codes.FailedPrecondition},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			ctx := t.Context()
			mock := newGRPCMockClient(t)

			grpcmock.HandleUnary(mock, tc.rpc,
				func(req *pb.SandboxTagsSetRequest) (*emptypb.Empty, error) {
					return nil, status.Errorf(tc.code, "server rejected the tags")
				})

			sb, err := mock.Sandboxes.FromID(ctx, tc.sandboxID, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())

			err = sb.SetTags(ctx, map[string]string{"env": "prod"}, nil)
			if tc.code == codes.InvalidArgument {
				g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
			} else {
				// Setting tags on a terminated Sandbox fails with FailedPrecondition.
				g.Expect(status.Code(err)).To(gomega.Equal(tc.code))
			}
			g.Expect(err.Error()).To(gomega.ContainSubstring("server rejected the tags"))

			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestSandboxExperimentalSetNameRejectsV1(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	sb, err := mock.Sandboxes.FromID(ctx, validV1SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	err = sb.ExperimentalSetName(ctx, "my-sandbox", nil)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("only supported for V2 sandboxes"))

	// No RPC should be sent when the version guard rejects the call.
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxExperimentalSetNameRejectsInvalidName(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	sb, err := mock.Sandboxes.FromID(ctx, validV2SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	err = sb.ExperimentalSetName(ctx, "bad name", nil)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("Invalid Sandbox name"))

	// Validation happens client-side, so no RPC should be sent.
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxFromIDRoutesUnrecognizedIDToV2(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	sandboxID := "sb-123"

	grpcmock.HandleUnary(mock, "SandboxWaitV2",
		func(req *pb.SandboxWaitRequest) (*pb.SandboxWaitResponse, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(sandboxID))
			g.Expect(req.GetTimeout()).To(gomega.Equal(float32(0)))
			return pb.SandboxWaitResponse_builder{
				Result: pb.GenericResult_builder{
					Status:   pb.GenericResult_GENERIC_STATUS_SUCCESS,
					Exitcode: 0,
				}.Build(),
			}.Build(), nil
		})

	sb, err := mock.Sandboxes.FromID(ctx, sandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).ShouldNot(gomega.BeNil())
	g.Expect(*exitCode).To(gomega.Equal(0))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxDetachIsNonDestructive(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	sandboxID := sb.SandboxID

	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())

	sbFromID, err := tc.Sandboxes.FromID(ctx, sandboxID, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbFromID)
	g.Expect(sbFromID.SandboxID).To(gomega.Equal(sandboxID))

	p, err := sbFromID.Exec(ctx, []string{"echo", "still running"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxDetachIsIdempotent(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	sbFromID, err := tc.Sandboxes.FromID(ctx, sb.SandboxID, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbFromID)

	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())
	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())
	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())
}

func TestSandboxTerminateThenDetachDoesNotError(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())
}

func TestSandboxDetachForbidsAllOperations(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	sbFromID, err := tc.Sandboxes.FromID(ctx, sb.SandboxID, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbFromID)

	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())

	errorMsg := "Unable to perform operation on a detached sandbox"

	_, err = sb.Exec(ctx, []string{"echo", "hello"}, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.CreateConnectToken(ctx, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.Tunnels(ctx, 30*time.Second, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.SnapshotFilesystem(ctx, &modal.SandboxSnapshotFilesystemParams{Timeout: 30 * time.Second})
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	err = sb.MountImage(ctx, "/abc", nil, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.SnapshotDirectory(ctx, "/abc", nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	err = sb.SetOutboundPolicy(ctx, &modal.OutboundPolicy{Routes: []modal.OutboundRoute{modal.OutboundRouteAny{}}})
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.Poll(ctx, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	err = sb.SetTags(ctx, map[string]string{}, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	_, err = sb.GetTags(ctx, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))

	err = sb.WaitUntilReady(ctx, 1*time.Second, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring(errorMsg))
}

func TestSandboxExecStdinStdout(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"sh", "-c", "while read line; do echo $line; done"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = p.Stdin.Write([]byte("foo\n"))
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	_, err = p.Stdin.Write([]byte("bar\n"))
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	err = p.Stdin.Close()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("foo\nbar\n"))
}

func TestSandboxExecWaitExitCode(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"sh", "-c", "exit 42"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(42))
}

func TestSandboxExecDoubleRead(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"echo", "hello"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output1, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output1)).To(gomega.Equal("hello\n"))

	output2, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output2)).To(gomega.Equal(""))

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxExecBinaryMode(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"printf", "\\x01\\x02\\x03"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, err := io.ReadAll(p.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(output).To(gomega.Equal([]byte{0x01, 0x02, 0x03}))

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxExecWithPty(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"echo", "hello"}, &modal.SandboxExecParams{PTY: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))
}

func TestSandboxExecWaitTimeout(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"sleep", "999"}, &modal.SandboxExecParams{Timeout: 1 * time.Second})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(128 + 9))
}

func TestSandboxExecOutputTimeout(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	p, err := sb.Exec(ctx, []string{"sh", "-c", "echo hi; sleep 999"}, &modal.SandboxExecParams{Timeout: 1 * time.Second})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, readErr := io.ReadAll(p.Stdout)
	if readErr != nil {
		g.Expect(readErr.Error()).To(gomega.ContainSubstring("deadline exceeded"))
		return
	}

	g.Expect(string(output)).To(gomega.Equal("hi\n"))

	exitCode, waitErr := p.Wait(ctx, nil)
	if waitErr != nil {
		// Deadline may have passed between stdout read completing and Wait() being called.
		g.Expect(waitErr.Error()).To(gomega.ContainSubstring("deadline exceeded"))
	} else {
		g.Expect(exitCode).To(gomega.Equal(137))
	}
}

func TestSandboxDoubleTerminateIsIdempotent(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// Terminating twice is not an error: the Sandbox is simply already stopped.
	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
}

func TestSandboxExecAfterTerminateFails(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// Terminate leaves the Sandbox attached, so the rejection comes from Modal
	// rather than from the client refusing to use a detached Sandbox.
	_, err = sb.Exec(ctx, []string{"echo", "hello"}, nil)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).ToNot(gomega.ContainSubstring("Unable to perform operation on a detached sandbox"))
}

func TestSandboxStdoutStaysReadableAfterTerminate(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command: []string{"sh", "-c", "echo line-one; echo line-two; sleep 60"},
	})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// Reading the first line blocks until the Sandbox is up, and the second line
	// is written right behind it, so both exist before the Sandbox is stopped.
	firstLine := make([]byte, len("line-one\n"))
	_, err = io.ReadFull(sb.Stdout, firstLine)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(string(firstLine)).To(gomega.Equal("line-one\n"))

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// Terminate leaves the Sandbox attached, so what it wrote is still readable.
	rest, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(string(rest)).To(gomega.ContainSubstring("line-two"))
}

func TestSandboxFirstStdoutReadAfterTerminate(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// The readiness probe gives the test something to wait on, so that
	// terminating the Sandbox does not race with its startup.
	probe, err := modal.NewExecProbe([]string{"true"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:        []string{"sh", "-c", "echo only-line; sleep 60"},
		ReadinessProbe: probe,
	})
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(sb.WaitUntilReady(ctx, time.Minute, nil)).To(gomega.Succeed())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// Nothing read this Sandbox's output before it was stopped, so the first
	// read has to open the stream against a Sandbox that has already finished.
	out, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(string(out)).To(gomega.ContainSubstring("only-line"))
}

// The same for a Sandbox created with the V2 backend.
func TestSandboxFirstStdoutReadAfterTerminateV2(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	// The readiness probe gives the test something to wait on, so that
	// terminating the Sandbox does not race with its startup.
	probe, err := modal.NewExecProbe([]string{"true"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:        []string{"sh", "-c", "echo only-line; sleep 60"},
		ReadinessProbe: probe,
	})
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(sb.WaitUntilReady(ctx, time.Minute, nil)).To(gomega.Succeed())

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	out, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(string(out)).To(gomega.ContainSubstring("only-line"))
}

func TestContainerProcessReadStdoutAfterSandboxTerminate(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	p, err := sb.Exec(ctx, []string{"sh", "-c", "echo exec-stdout; echo exec-stderr >&2"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))

	_, err = sb.Terminate(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// The client no longer refuses these reads. Whether the output survives is
	// up to Modal, which may already have dropped what a terminated Sandbox's
	// exec'd processes wrote, so accept output or an error from Modal here --
	// but never a client-side refusal.
	_, err = io.ReadAll(p.Stdout)
	if err != nil {
		g.Expect(err.Error()).ToNot(gomega.ContainSubstring("Unable to perform operation on a detached sandbox"))
	}

	_, err = io.ReadAll(p.Stderr)
	if err != nil {
		g.Expect(err.Error()).ToNot(gomega.ContainSubstring("Unable to perform operation on a detached sandbox"))
	}
}

func TestContainerProcessWriteStinAfterDetach(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{Command: []string{"cat"}})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	sbFromID, err := tc.Sandboxes.FromID(ctx, sb.SandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sbFromID)

	p, err := sb.Exec(ctx, []string{"cat"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	err = sb.Detach()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	_, err = p.Stdin.Write([]byte("this is input that should be mirrored by cat"))
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("ClientClosedError: Unable to perform operation on a detached sandbox"))
}

func TestContainerProcessReadStdoutAfterSandboxDetach(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ToNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	p, err := sb.Exec(ctx, []string{"sh", "-c", "echo exec-stdout; echo exec-stderr >&2"}, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	exitCode, err := p.Wait(ctx, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(0))

	err = sb.Detach()
	g.Expect(err).ToNot(gomega.HaveOccurred())

	_, err = io.ReadAll(p.Stdout)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("ClientClosedError: Unable to perform operation on a detached sandbox"))

	_, err = io.ReadAll(p.Stderr)
	g.Expect(err).To(gomega.HaveOccurred())
	g.Expect(err.Error()).To(gomega.ContainSubstring("ClientClosedError: Unable to perform operation on a detached sandbox"))
}

func TestSandboxCreateWithEnv(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Env:     map[string]string{"FOO": "bar"},
		Command: []string{"printenv", "FOO"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer terminateSandbox(g, sb)

	output, err := io.ReadAll(sb.Stdout)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(string(output)).To(gomega.Equal("bar\n"))
}

func TestSandboxCreatePassesEnvAsSecretSources(t *testing.T) {
	// Unset MODAL_IMAGE_BUILDER_VERSION so the build resolves it via EnvironmentGetOrCreate.
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "")
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)
	registerSandboxCreateDeps(mock)

	// No SecretGetOrCreate handler is registered: Create routes to V2, which
	// passes env vars via secret_sources instead of a server-side Secret.
	grpcmock.HandleUnary(mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetEphemeralSecrets()).To(gomega.BeNil())
			g.Expect(secretSourceValues(req.GetSecretSources())).To(gomega.Equal([]any{map[string]string{"FOO": "bar"}}))
			g.Expect(req.GetDefinition().GetSecretIds()).To(gomega.BeEmpty())
			return pb.SandboxCreateV2Response_builder{SandboxId: validV2SandboxID}.Build(), nil
		},
	)

	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	image := mock.Images.FromRegistry("alpine:3.21", nil)

	sb, err := mock.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Env: map[string]string{"FOO": "bar"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).To(gomega.Equal(validV2SandboxID))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxCreateHydratesCloudBucketMountSecret(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "")
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)
	registerSandboxCreateDeps(mock)

	grpcmock.HandleUnary(mock, "SecretGetOrCreate",
		func(req *pb.SecretGetOrCreateRequest) (*pb.SecretGetOrCreateResponse, error) {
			g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"AWS_SECRET_ACCESS_KEY": "shh"}))
			return pb.SecretGetOrCreateResponse_builder{SecretId: "st-bucket"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			mounts := req.GetDefinition().GetCloudBucketMounts()
			g.Expect(mounts).To(gomega.HaveLen(1))
			g.Expect(mounts[0].GetCredentialsSecretId()).To(gomega.Equal("st-bucket"))
			return pb.SandboxCreateV2Response_builder{SandboxId: validV2SandboxID}.Build(), nil
		},
	)

	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	image := mock.Images.FromRegistry("alpine:3.21", nil)

	// A lazy (FromMap) Secret used as cloud bucket credentials must be hydrated.
	bucketSecret, err := mock.Secrets.FromMap(ctx, map[string]string{"AWS_SECRET_ACCESS_KEY": "shh"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	mount, err := mock.CloudBucketMounts.New("my-bucket", &modal.CloudBucketMountParams{Secret: bucketSecret})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	sb, err := mock.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		CloudBucketMounts: map[string]*modal.CloudBucketMount{"/mnt/bucket": mount},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).To(gomega.Equal(validV2SandboxID))

	// The mount's lazy Secret was hydrated in place.
	g.Expect(bucketSecret.SecretID).To(gomega.Equal("st-bucket"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxFromIDLookupMock(t *testing.T) {
	t.Parallel()
	for _, version := range []struct{ name, id, rpc, taskRPC string }{
		{"v1", validV1SandboxID, "SandboxWait", "SandboxGetTaskId"},
		{"v2", validV2SandboxID, "SandboxWaitV2", "SandboxGetTaskIdV2"},
	} {
		for _, state := range []string{"running", "terminated", "metadata-result", "missing"} {
			t.Run(version.name+"/"+state, func(t *testing.T) {
				t.Parallel()
				g := gomega.NewWithT(t)
				ctx := t.Context()
				mock := newGRPCMockClient(t)
				var calls atomic.Int32
				grpcmock.HandleUnary(mock, version.rpc, func(req *pb.SandboxWaitRequest) (*pb.SandboxWaitResponse, error) {
					calls.Add(1)
					g.Expect(req.GetSandboxId()).To(gomega.Equal(version.id))
					g.Expect(req.GetTimeout()).To(gomega.BeZero())
					if state == "missing" {
						return nil, status.Error(codes.NotFound, "unknown sandbox")
					}
					metadata := pb.SandboxHandleMetadata_builder{AppId: "ap-lookup"}
					resp := pb.SandboxWaitResponse_builder{}
					result := pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_TERMINATED}.Build()
					if state == "terminated" {
						resp.Result = result
					}
					if state == "metadata-result" {
						metadata.Result = result
					}
					resp.Metadata = metadata.Build()
					return resp.Build(), nil
				})
				sb, err := mock.Sandboxes.FromID(ctx, version.id, nil)
				g.Expect(calls.Load()).To(gomega.BeZero())
				g.Expect(err).NotTo(gomega.HaveOccurred())
				if state == "missing" {
					_, err = sb.Poll(ctx, nil)
					g.Expect(status.Code(err)).To(gomega.Equal(codes.NotFound))
				} else {
					g.Expect(err).NotTo(gomega.HaveOccurred())
					g.Expect(sb.SandboxID).To(gomega.Equal(version.id))
					if state == "running" {
						result, err := sb.Poll(ctx, nil)
						g.Expect(err).NotTo(gomega.HaveOccurred())
						g.Expect(result).To(gomega.BeNil())
					} else {
						result, err := sb.Poll(ctx, nil)
						g.Expect(err).NotTo(gomega.HaveOccurred())
						g.Expect(result).NotTo(gomega.BeNil())
						g.Expect(*result).To(gomega.Equal(137))
						exitCode, err := sb.Wait(ctx, nil)
						g.Expect(err).NotTo(gomega.HaveOccurred())
						g.Expect(exitCode).To(gomega.Equal(137))
					}
					grpcmock.HandleUnary(mock, version.taskRPC, func(*pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
						taskID := "ta-lookup"
						return pb.SandboxGetTaskIdResponse_builder{TaskId: &taskID}.Build(), nil
					})
					grpcmock.HandleUnary(mock, "AppFetchLogs", func(req *pb.AppFetchLogsRequest) (*pb.AppFetchLogsResponse, error) {
						g.Expect(req.GetAppId()).To(gomega.Equal("ap-lookup"))
						return pb.AppFetchLogsResponse_builder{Batches: []*pb.TaskLogsBatch{
							pb.TaskLogsBatch_builder{TaskId: "ta-lookup", Items: []*pb.TaskLogs{
								pb.TaskLogs_builder{Data: "lookup log\n", Timestamp: float64(time.Now().Unix())}.Build(),
							}}.Build(),
						}}.Build(), nil
					})
					entries, err := sb.Logs.Tail(ctx, &modal.LogTailParams{Entries: 1})
					g.Expect(err).NotTo(gomega.HaveOccurred())
					for _, err := range entries {
						g.Expect(err).NotTo(gomega.HaveOccurred())
					}
				}
				g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
				g.Expect(calls.Load()).To(gomega.Equal(int32(1)))
			})
		}
	}
}
