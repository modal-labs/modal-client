package test

import (
	"context"
	"net/http"
	"testing"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
)

func newTestClient(t *testing.T) *modal.Client {
	t.Helper()

	c, err := modal.NewClient()
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		c.Close()

		// Close idle http connections to silence goleak.
		http.DefaultClient.CloseIdleConnections()
	})

	return c
}

func newGRPCMockClient(t *testing.T) *grpcmock.MockClient {
	t.Helper()

	mock := grpcmock.NewMockClient()

	t.Cleanup(func() {
		mock.Close()
	})

	return mock
}

func createSandbox(ctx context.Context, g *gomega.WithT, tc *modal.Client) *modal.Sandbox {
	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image := tc.Images.FromRegistry("alpine:3.21", nil)

	sb, err := tc.Sandboxes.Create(ctx, app, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).ShouldNot(gomega.BeEmpty())

	return sb
}

func terminateSandbox(g *gomega.WithT, sb *modal.Sandbox) {
	_, err := sb.Terminate(context.Background(), nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
}

// secretSourceValues returns each source as its SecretID or its inline env
// map, in the order they are applied.
func secretSourceValues(sources []*pb.SecretSource) []any {
	values := make([]any, 0, len(sources))
	for _, source := range sources {
		if source.HasSecretId() {
			values = append(values, source.GetSecretId())
		} else {
			values = append(values, source.GetEnv().GetContents())
		}
	}
	return values
}

// registerSandboxCreateDeps registers mock handlers for the RPCs that a Sandbox
// create issues before the SandboxCreate/SandboxCreateV2 call: app lookup,
// image builder version, and image build.
func registerSandboxCreateDeps(mock *grpcmock.MockClient) {
	grpcmock.HandleUnary(mock, "AppGetOrCreate",
		func(req *pb.AppGetOrCreateRequest) (*pb.AppGetOrCreateResponse, error) {
			return pb.AppGetOrCreateResponse_builder{AppId: "ap-123"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-test",
				Metadata: pb.EnvironmentMetadata_builder{
					Name:     "test",
					Settings: pb.EnvironmentSettings_builder{ImageBuilderVersion: "2025.06"}.Build(),
				}.Build(),
			}.Build(), nil
		},
	)
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-123",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)
}
