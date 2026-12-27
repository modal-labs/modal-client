package modal

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"testing"

	"github.com/onsi/gomega"
)

// This satisfies sandboxForFilesystem and panics if exec is ever called.
type panicSandbox struct{}

func (panicSandbox) execForFilesystem(context.Context, []string, *SandboxExecParams) (*ContainerProcess, error) {
	panic("exec must not be called when path validation fails")
}

func newValidationFilesystem() *SandboxFilesystem {
	return &SandboxFilesystem{sandbox: panicSandbox{}, logger: slog.Default()}
}

// ---------------------------------------------------------------------------
// Unit tests that throw before exec.
// ---------------------------------------------------------------------------

func TestSandboxFsCopyFromLocalErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().CopyFromLocal(context.Background(), "/any/local/path", "relative/path.bin", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsCopyToLocalErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().CopyToLocal(context.Background(), "relative/path.bin", "/any/local/path", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsListFilesErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	_, err := newValidationFilesystem().ListFiles(context.Background(), "relative/path", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsMakeDirectoryErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().MakeDirectory(context.Background(), "relative/path", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsReadBytesErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	_, err := newValidationFilesystem().ReadBytes(context.Background(), "relative/path.bin", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsReadTextErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	_, err := newValidationFilesystem().ReadText(context.Background(), "relative/path.txt", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsRemoveErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().Remove(context.Background(), "relative/path.txt", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsStatErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	_, err := newValidationFilesystem().Stat(context.Background(), "relative/path.txt", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsWatchErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	_, err := newValidationFilesystem().Watch(context.Background(), "relative/path", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsWriteBytesErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().WriteBytes(context.Background(), []byte("data"), "relative/path.bin", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

func TestSandboxFsWriteTextErrorsOnRelativeRemotePath(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	err := newValidationFilesystem().WriteText(context.Background(), "data", "relative/path.txt", nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
}

// recordingSandbox satisfies sandboxForFilesystem, records the exec params of
// each call, and fails every exec.
type recordingSandbox struct {
	mu     sync.Mutex
	params []*SandboxExecParams
}

func (r *recordingSandbox) execForFilesystem(_ context.Context, _ []string, params *SandboxExecParams) (*ContainerProcess, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.params = append(r.params, params)
	return nil, errors.New("exec failed")
}

func TestSandboxFsOperationsDoNotAwaitReadiness(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := context.Background()
	sb := &recordingSandbox{}
	fsys := &SandboxFilesystem{sandbox: sb, logger: slog.Default()}

	_, _ = fsys.ListFiles(ctx, "/tmp", nil)
	_ = fsys.MakeDirectory(ctx, "/tmp/d", nil)
	_, _ = fsys.ReadText(ctx, "/tmp/f", nil)
	_ = fsys.Remove(ctx, "/tmp/f", nil)
	_, _ = fsys.Stat(ctx, "/tmp/f", nil)
	_ = fsys.WriteText(ctx, "data", "/tmp/f", nil)

	g.Expect(sb.params).To(gomega.HaveLen(6))
	for _, params := range sb.params {
		g.Expect(params).ToNot(gomega.BeNil())
		g.Expect(params.awaitReadiness).To(gomega.HaveValue(gomega.BeFalse()))
	}
}
