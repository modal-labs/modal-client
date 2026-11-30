package test

import (
	"testing"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/protobuf/proto"
)

func TestSandboxCreateV1RequestsV2OidcSubjectMock(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "0")
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SandboxCreateRequest
	grpcmock.HandleUnary(mock, "SandboxCreate",
		func(req *pb.SandboxCreateRequest) (*pb.SandboxCreateResponse, error) {
			createReq = req
			return pb.SandboxCreateResponse_builder{SandboxId: "sb-nGEijt9WbBMlGrsPH9FOaC"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(mock, "SandboxGetTaskId",
		func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
			return pb.SandboxGetTaskIdResponse_builder{TaskId: proto.String("ta-123")}.Build(), nil
		},
	)

	// Leave IncludeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
	_, err := mock.Sandboxes.Create(t.Context(), &modal.App{AppID: "ap-1"}, &modal.Image{ImageID: "im-1"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(createReq.GetDefinition().GetOidcSubjectVersion()).To(gomega.Equal(pb.OidcSubjectVersion_OIDC_SUBJECT_VERSION_V2))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestSandboxCreateV2RequestsV2OidcSubjectMock(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_V2", "1")
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SandboxCreateV2Request
	grpcmock.HandleUnary(mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			createReq = req
			return pb.SandboxCreateV2Response_builder{SandboxId: "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"}.Build(), nil
		},
	)

	// Leave IncludeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
	_, err := mock.Sandboxes.Create(t.Context(), &modal.App{AppID: "ap-1"}, &modal.Image{ImageID: "im-1"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(createReq.GetDefinition().GetOidcSubjectVersion()).To(gomega.Equal(pb.OidcSubjectVersion_OIDC_SUBJECT_VERSION_V2))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}
