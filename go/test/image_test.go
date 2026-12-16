package test

import (
	"strings"
	"testing"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/emptypb"
)

func handleImageLayer(g *gomega.WithT, mock *grpcmock.MockClient, baseImageID, imageID string, secretIDs []string, commands ...string) {
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal(commands))
			if baseImageID == "" {
				g.Expect(image.GetBaseImages()).To(gomega.BeEmpty())
			} else {
				g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
				g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal(baseImageID))
			}
			if secretIDs == nil {
				g.Expect(image.GetSecretIds()).To(gomega.BeEmpty())
			} else {
				g.Expect(image.GetSecretIds()).To(gomega.Equal(secretIDs))
			}
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: imageID,
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		})
}

func TestImageFromId(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "ImageFromId",
		func(req *pb.ImageFromIdRequest) (*pb.ImageFromIdResponse, error) {
			g.Expect(req.GetImageId()).To(gomega.Equal("im-123"))
			return pb.ImageFromIdResponse_builder{ImageId: "im-123"}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "ImageFromId",
		func(req *pb.ImageFromIdRequest) (*pb.ImageFromIdResponse, error) {
			g.Expect(req.GetImageId()).To(gomega.Equal("im-nonexistent"))
			return nil, status.Error(codes.NotFound, "not found")
		})

	imageFromID, err := mock.Images.FromID(ctx, "im-123", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(imageFromID.ImageID).Should(gomega.Equal("im-123"))

	_, err = mock.Images.FromID(ctx, "im-nonexistent", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.MatchRegexp("Image .+ not found")))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromName(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock,
		"ImageGetByTag",
		func(req *pb.ImageGetByTagRequest) (*pb.ImageGetByTagResponse, error) {
			g.Expect(req.GetEnvironmentName()).To(gomega.Equal("dev"))
			g.Expect(req.GetTag()).To(gomega.Equal("analytics-runtime:v1"))
			return pb.ImageGetByTagResponse_builder{ImageId: "im-tagged"}.Build(), nil
		},
	)

	image, err := mock.Images.FromName(ctx, "analytics-runtime:v1", &modal.ImageFromNameParams{
		Environment: "dev",
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-tagged"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageNamedRefsRejectImageIDNames(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	_, err := mock.Images.FromName(ctx, "im-looks-like-an-id", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("cannot start with 'im-'")))

	image := mock.Images.FromRegistry("alpine:3.21", nil)
	image.ImageID = "im-built"
	err = image.Publish(ctx, "im-looks-like-an-id", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("cannot start with 'im-'")))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromRegistry(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleImageLayer(g, mock, "", "im-123", nil, "FROM alpine:3.21")

	image, err := mock.Images.FromRegistry("alpine:3.21", nil).Build(ctx, &modal.App{AppID: "ap-test"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).Should(gomega.Equal("im-123"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImagePublish(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock,
		"ImagePublish",
		func(req *pb.ImagePublishRequest) (*pb.ImagePublishResponse, error) {
			g.Expect(req.GetImageId()).To(gomega.Equal("im-built"))
			g.Expect(req.GetEnvironmentName()).To(gomega.Equal("dev"))
			g.Expect(req.GetAllowPublic()).To(gomega.BeFalse())
			g.Expect(req.GetTag()).To(gomega.Equal("analytics-runtime:v1"))
			return pb.ImagePublishResponse_builder{
				ImageId:    req.GetImageId(),
				RevisionId: "ir-01H00000000000000000000000",
			}.Build(), nil
		},
	)

	image := mock.Images.FromRegistry("alpine:3.21", nil)
	image.ImageID = "im-built"
	err := image.Publish(ctx, "analytics-runtime:v1", &modal.ImagePublishParams{
		Environment: "dev",
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImagePublishRequiresBuiltImage(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	image := mock.Images.FromRegistry("alpine:3.21", nil)
	err := image.Publish(ctx, "analytics-runtime", nil)
	g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
}

func TestImageFromNameAllowsSlash(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock,
		"ImageGetByTag",
		func(req *pb.ImageGetByTagRequest) (*pb.ImageGetByTagResponse, error) {
			g.Expect(req.GetEnvironmentName()).To(gomega.Equal(""))
			g.Expect(req.GetTag()).To(gomega.Equal("my-env/my-image:latest"))
			return pb.ImageGetByTagResponse_builder{ImageId: "im-slash"}.Build(), nil
		},
	)

	image, err := mock.Images.FromName(ctx, "my-env/my-image", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-slash"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromNameRejectsInvalidNames(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	badNames := []string{"name with spaces", strings.Repeat("a", 65), "ap-" + strings.Repeat("a", 22), ":latest"}
	for _, bad := range badNames {
		_, err := mock.Images.FromName(ctx, bad, nil)
		g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("Invalid Image")), "expected error for %q", bad)
	}

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromNameRejectsEnvironmentWithSlash(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	_, err := mock.Images.FromName(ctx, "my-env/my-image", &modal.ImageFromNameParams{
		Environment: "other-env",
	})
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("Cannot specify 'Environment'")))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromNameAllowsMultiSlash(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock,
		"ImageGetByTag",
		func(req *pb.ImageGetByTagRequest) (*pb.ImageGetByTagResponse, error) {
			g.Expect(req.GetEnvironmentName()).To(gomega.Equal(""))
			g.Expect(req.GetTag()).To(gomega.Equal("my-workspace/my-env/my-image:latest"))
			return pb.ImageGetByTagResponse_builder{ImageId: "im-multi-slash"}.Build(), nil
		},
	)

	image, err := mock.Images.FromName(ctx, "my-workspace/my-env/my-image", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-multi-slash"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromNameRejectsEmptyPartsInSlashName(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	_, err := mock.Images.FromName(ctx, "/my-image", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("prefix must be non-empty")))

	_, err = mock.Images.FromName(ctx, "my-env/", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("name after '/' must be non-empty")))

	_, err = mock.Images.FromName(ctx, "/", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("prefix must be non-empty")))

	_, err = mock.Images.FromName(ctx, "my-workspace/my-env/", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("name after '/' must be non-empty")))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromAwsEcr(t *testing.T) {
	t.Skip("The libmodal-aws-ecr-test Secret's credentials are rejected by ECR; re-enable once they are rotated.")

	// Pin the Image Builder version so the Image built by earlier runs is reused instead of rebuilt.
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")

	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	secret, err := tc.Secrets.FromName(ctx, "libmodal-aws-ecr-test", &modal.SecretFromNameParams{
		RequiredKeys: []string{"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := tc.Images.FromAwsEcr("459781239556.dkr.ecr.us-east-1.amazonaws.com/ecr-private-registry-test-7522615:python", secret, nil).Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).Should(gomega.HavePrefix("im-"))
}

func TestImageFromGcpArtifactRegistry(t *testing.T) {
	t.Skip("The libmodal-gcp-artifact-registry-test Secret's credentials are rejected by Artifact Registry; re-enable once they are rotated.")

	// Pin the Image Builder version so the Image built by earlier runs is reused instead of rebuilt.
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	app, err := tc.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	secret, err := tc.Secrets.FromName(ctx, "libmodal-gcp-artifact-registry-test", &modal.SecretFromNameParams{
		RequiredKeys: []string{"SERVICE_ACCOUNT_JSON"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := tc.Images.FromGcpArtifactRegistry("us-east1-docker.pkg.dev/modal-prod-367916/private-repo-test/my-image", secret, nil).Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).Should(gomega.HavePrefix("im-"))
}

func TestCreateSandboxWithImage(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleImageLayer(g, mock, "", "im-123", nil, "FROM alpine:3.21")
	grpcmock.HandleUnary(mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetDefinition().GetImageId()).To(gomega.Equal("im-123"))
			return pb.SandboxCreateV2Response_builder{SandboxId: validV2SandboxID}.Build(), nil
		})

	image := mock.Images.FromRegistry("alpine:3.21", nil)
	g.Expect(image.ImageID).Should(gomega.BeEmpty())

	_, err := mock.Sandboxes.Create(ctx, &modal.App{AppID: "ap-test"}, image, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(image.ImageID).Should(gomega.Equal("im-123"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageDelete(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "ImageDelete",
		func(req *pb.ImageDeleteRequest) (*emptypb.Empty, error) {
			g.Expect(req.GetImageId()).To(gomega.Equal("im-123"))
			return &emptypb.Empty{}, nil
		})
	grpcmock.HandleUnary(mock, "ImageDelete",
		func(req *pb.ImageDeleteRequest) (*emptypb.Empty, error) {
			g.Expect(req.GetImageId()).To(gomega.Equal("im-nonexistent"))
			return nil, status.Error(codes.NotFound, "not found")
		})

	err := mock.Images.Delete(ctx, "im-123", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	err = mock.Images.Delete(ctx, "im-nonexistent", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.MatchRegexp("Image .+ not found")))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommands(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleImageLayer(g, mock, "", "im-base", nil, "FROM alpine:3.21")
	handleImageLayer(g, mock, "im-base", "im-layer", nil, "FROM base", "RUN echo hey > /root/hello.txt")
	grpcmock.HandleUnary(mock, "SandboxCreateV2",
		func(req *pb.SandboxCreateV2Request) (*pb.SandboxCreateV2Response, error) {
			g.Expect(req.GetDefinition().GetImageId()).To(gomega.Equal("im-layer"))
			g.Expect(req.GetDefinition().GetEntrypointArgs()).To(gomega.Equal([]string{"cat", "/root/hello.txt"}))
			return pb.SandboxCreateV2Response_builder{SandboxId: validV2SandboxID}.Build(), nil
		})

	image := mock.Images.FromRegistry("alpine:3.21", nil).DockerfileCommands(
		[]string{"RUN echo hey > /root/hello.txt"},
		nil,
	)

	_, err := mock.Sandboxes.Create(ctx, &modal.App{AppID: "ap-test"}, image, &modal.SandboxCreateParams{
		Command: []string{"cat", "/root/hello.txt"},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommandsEmptyArrayNoOp(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	image1 := mock.Images.FromRegistry("alpine:3.21", nil)
	image2 := image1.DockerfileCommands([]string{}, nil)
	g.Expect(image2).Should(gomega.BeIdenticalTo(image1))
}

func TestDockerfileCommandsFromNameUsesResolvedImageAsBase(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock,
		"ImageGetByTag",
		func(req *pb.ImageGetByTagRequest) (*pb.ImageGetByTagResponse, error) {
			g.Expect(req.GetTag()).To(gomega.Equal("analytics-runtime:latest"))
			return pb.ImageGetByTagResponse_builder{ImageId: "im-tagged"}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock,
		"ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM base", "RUN echo layer"}))
			g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
			g.Expect(image.GetBaseImages()[0].GetDockerTag()).To(gomega.Equal("base"))
			g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal("im-tagged"))

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	image, err := mock.Images.FromName(ctx, "analytics-runtime", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	builtImage, err := image.DockerfileCommands([]string{"RUN echo layer"}, nil).
		Build(ctx, &modal.App{AppID: "ap-test"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(builtImage.ImageID).To(gomega.Equal("im-layer"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommandsFromBuiltRegistryImageDropsRegistryConfig(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "SecretGetInfo",
		func(req *pb.SecretGetInfoRequest) (*pb.SecretGetInfoResponse, error) {
			g.Expect(req.GetSecretId()).To(gomega.Equal("sc-registry"))
			return pb.SecretGetInfoResponse_builder{
				Metadata: pb.SecretMetadata_builder{Keys: []string{"REGISTRY_USERNAME", "REGISTRY_PASSWORD"}}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock,
		"ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM private.example.com/app:latest"}))
			g.Expect(image.GetBaseImages()).To(gomega.BeEmpty())
			g.Expect(image.HasImageRegistryConfig()).To(gomega.BeTrue())
			g.Expect(image.GetImageRegistryConfig().GetRegistryAuthType()).To(gomega.Equal(pb.RegistryAuthType_REGISTRY_AUTH_TYPE_STATIC_CREDS))
			g.Expect(image.GetImageRegistryConfig().GetSecretId()).To(gomega.Equal("sc-registry"))

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-private-base",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock,
		"ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM base", "RUN echo layer"}))
			g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
			g.Expect(image.GetBaseImages()[0].GetDockerTag()).To(gomega.Equal("base"))
			g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal("im-private-base"))
			g.Expect(image.HasImageRegistryConfig()).To(gomega.BeFalse())

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	app := &modal.App{AppID: "ap-test"}
	registrySecret := &modal.Secret{SecretID: "sc-registry"}
	baseImage, err := mock.Images.FromRegistry(
		"private.example.com/app:latest",
		&modal.ImageFromRegistryParams{Secret: registrySecret},
	).Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	builtImage, err := baseImage.DockerfileCommands([]string{"RUN echo layer"}, nil).Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(builtImage.ImageID).To(gomega.Equal("im-layer"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageFromRegistryHydratesLazyRegistrySecret(t *testing.T) {
	// Pin the image builder version to the 2024.10 release so the build resolves it
	// locally instead of calling EnvironmentGetOrCreate (not mocked here).
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	// A registry-auth Secret created via FromMap is lazy, so it must be hydrated
	// when the Image is built (not when the Image is constructed).
	grpcmock.HandleUnary(mock, "SecretGetOrCreate",
		func(req *pb.SecretGetOrCreateRequest) (*pb.SecretGetOrCreateResponse, error) {
			g.Expect(req.GetObjectCreationType()).To(gomega.Equal(pb.ObjectCreationType_OBJECT_CREATION_TYPE_EPHEMERAL))
			g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"REGISTRY_USERNAME": "me", "REGISTRY_PASSWORD": "shh"}))
			return pb.SecretGetOrCreateResponse_builder{SecretId: "st-registry"}.Build(), nil
		},
	)
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.HasImageRegistryConfig()).To(gomega.BeTrue())
			g.Expect(image.GetImageRegistryConfig().GetRegistryAuthType()).To(gomega.Equal(pb.RegistryAuthType_REGISTRY_AUTH_TYPE_STATIC_CREDS))
			g.Expect(image.GetImageRegistryConfig().GetSecretId()).To(gomega.Equal("st-registry"))
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-private",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	registrySecret, err := mock.Secrets.FromMap(ctx, map[string]string{"REGISTRY_USERNAME": "me", "REGISTRY_PASSWORD": "shh"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(registrySecret.SecretID).To(gomega.BeEmpty())

	image, err := mock.Images.FromRegistry(
		"private.example.com/app:latest",
		&modal.ImageFromRegistryParams{Secret: registrySecret},
	).Build(ctx, &modal.App{AppID: "ap-test"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-private"))

	// The lazy registry Secret was hydrated in place during Build.
	g.Expect(registrySecret.SecretID).To(gomega.Equal("st-registry"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestImageRegistryAuthTypes(t *testing.T) {
	cases := []struct {
		name     string
		build    func(c *modal.Client, secret *modal.Secret) *modal.Image
		authType pb.RegistryAuthType
	}{
		{
			name: "AwsEcr",
			build: func(c *modal.Client, secret *modal.Secret) *modal.Image {
				return c.Images.FromAwsEcr("123.dkr.ecr.us-east-1.amazonaws.com/repo:tag", secret, nil)
			},
			authType: pb.RegistryAuthType_REGISTRY_AUTH_TYPE_AWS,
		},
		{
			name: "GcpArtifactRegistry",
			build: func(c *modal.Client, secret *modal.Secret) *modal.Image {
				return c.Images.FromGcpArtifactRegistry("us-east1-docker.pkg.dev/p/r/img", secret, nil)
			},
			authType: pb.RegistryAuthType_REGISTRY_AUTH_TYPE_GCP,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			// Pin the image builder version to the 2024.10 release so the build resolves it
			// locally instead of calling EnvironmentGetOrCreate (not mocked here).
			t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

			g := gomega.NewWithT(t)
			ctx := t.Context()
			mock := newGRPCMockClient(t)

			grpcmock.HandleUnary(mock, "ImageGetOrCreate",
				func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
					cfg := req.GetImage().GetImageRegistryConfig()
					g.Expect(req.GetImage().HasImageRegistryConfig()).To(gomega.BeTrue())
					g.Expect(cfg.GetRegistryAuthType()).To(gomega.Equal(tt.authType))
					g.Expect(cfg.GetSecretId()).To(gomega.Equal("st-creds"))
					return pb.ImageGetOrCreateResponse_builder{
						ImageId: "im-built",
						Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
					}.Build(), nil
				},
			)

			secret := &modal.Secret{SecretID: "st-creds"}
			image, err := tt.build(mock.Client, secret).Build(ctx, &modal.App{AppID: "ap-test"}, nil)
			g.Expect(err).ShouldNot(gomega.HaveOccurred())
			g.Expect(image.ImageID).To(gomega.Equal("im-built"))

			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestImageBuildHydratesLayerSecret(t *testing.T) {
	// Pin the image builder version to the 2024.10 release so the build resolves it
	// locally instead of calling EnvironmentGetOrCreate (not mocked here).
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	// A lazy (FromMap) Secret attached to a Dockerfile layer must be hydrated at
	// Build time so its SecretID can be sent in the ImageGetOrCreate request.
	grpcmock.HandleUnary(mock, "SecretGetOrCreate",
		func(req *pb.SecretGetOrCreateRequest) (*pb.SecretGetOrCreateResponse, error) {
			g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"TOKEN": "abc"}))
			return pb.SecretGetOrCreateResponse_builder{SecretId: "st-layer"}.Build(), nil
		},
	)
	// Layer 0: the FROM alpine base layer, no secrets.
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			g.Expect(req.GetImage().GetDockerfileCommands()).To(gomega.Equal([]string{"FROM alpine:3.21"}))
			g.Expect(req.GetImage().GetSecretIds()).To(gomega.BeEmpty())
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-base",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)
	// Layer 1: the RUN layer that carries the hydrated layer Secret.
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			g.Expect(req.GetImage().GetSecretIds()).To(gomega.ContainElement("st-layer"))
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	secret, err := mock.Secrets.FromMap(ctx, map[string]string{"TOKEN": "abc"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := mock.Images.FromRegistry("alpine:3.21", nil).
		DockerfileCommands([]string{"RUN echo hi"}, &modal.ImageDockerfileCommandsParams{Secrets: []*modal.Secret{secret}}).
		Build(ctx, &modal.App{AppID: "ap-test"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).To(gomega.Equal("im-layer"))

	// The lazy layer Secret was hydrated in place.
	g.Expect(secret.SecretID).To(gomega.Equal("st-layer"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommandsChaining(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)

	handleImageLayer(g, mock, "", "im-base", nil, "FROM alpine:3.21")
	handleImageLayer(g, mock, "im-base", "im-layer1", nil, "FROM base", "RUN echo ${SECRET:-unset} > /root/layer1.txt")
	grpcmock.HandleUnary(mock, "SecretGetOrCreate",
		func(req *pb.SecretGetOrCreateRequest) (*pb.SecretGetOrCreateResponse, error) {
			g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"SECRET": "hello"}))
			return pb.SecretGetOrCreateResponse_builder{SecretId: "st-secret"}.Build(), nil
		})
	handleImageLayer(g, mock, "im-layer1", "im-layer2", []string{"st-secret"}, "FROM base", "RUN echo ${SECRET:-unset} > /root/layer2.txt")
	handleImageLayer(g, mock, "im-layer2", "im-layer3", nil, "FROM base", "RUN echo ${SECRET:-unset} > /root/layer3.txt")
	grpcmock.HandleUnary(mock, "SecretGetOrCreate",
		func(req *pb.SecretGetOrCreateRequest) (*pb.SecretGetOrCreateResponse, error) {
			g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"SECRET": "hello again"}))
			return pb.SecretGetOrCreateResponse_builder{SecretId: "st-env"}.Build(), nil
		})
	handleImageLayer(g, mock, "im-layer3", "im-layer4", []string{"st-env"}, "FROM base", "RUN echo ${SECRET:-unset} > /root/layer4.txt")

	secret, err := mock.Secrets.FromMap(ctx, map[string]string{"SECRET": "hello"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	image, err := mock.Images.FromRegistry("alpine:3.21", nil).
		DockerfileCommands([]string{"RUN echo ${SECRET:-unset} > /root/layer1.txt"}, nil).
		DockerfileCommands([]string{"RUN echo ${SECRET:-unset} > /root/layer2.txt"}, &modal.ImageDockerfileCommandsParams{
			Secrets: []*modal.Secret{secret},
		}).
		DockerfileCommands([]string{"RUN echo ${SECRET:-unset} > /root/layer3.txt"}, nil).
		DockerfileCommands([]string{"RUN echo ${SECRET:-unset} > /root/layer4.txt"}, &modal.ImageDockerfileCommandsParams{
			Env: map[string]string{"SECRET": "hello again"},
		}).
		Build(ctx, &modal.App{AppID: "ap-test"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(image.ImageID).Should(gomega.Equal("im-layer4"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommandsCopyCommandValidation(t *testing.T) {
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
	g := gomega.NewWithT(t)
	ctx := t.Context()
	mock := newGRPCMockClient(t)
	app := &modal.App{AppID: "ap-test"}

	image := mock.Images.FromRegistry("alpine:3.21", nil)

	handleImageLayer(g, mock, "", "im-base", nil, "FROM alpine:3.21")
	handleImageLayer(g, mock, "im-base", "im-copy", nil, "FROM base", "COPY --from=alpine:latest /etc/os-release /tmp/os-release")
	validImage := image.DockerfileCommands(
		[]string{"COPY --from=alpine:latest /etc/os-release /tmp/os-release"},
		nil,
	)
	_, err := validImage.Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	invalidImage := image.DockerfileCommands(
		[]string{"COPY ./file.txt /root/"},
		nil,
	)
	_, err = invalidImage.Build(ctx, app, nil)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("COPY commands that copy from local context are not yet supported"))

	handleImageLayer(g, mock, "", "im-base", nil, "FROM alpine:3.21")
	handleImageLayer(g, mock, "im-base", "im-run", nil, "FROM base", "RUN echo 'COPY ./file.txt /root/'")
	runImage := image.DockerfileCommands(
		[]string{"RUN echo 'COPY ./file.txt /root/'"},
		nil,
	)
	_, err = runImage.Build(ctx, app, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	multiInvalidImage := image.DockerfileCommands(
		[]string{
			"RUN echo hey",
			"copy ./file.txt /root/",
			"RUN echo hey",
		},
		nil,
	)
	_, err = multiInvalidImage.Build(ctx, app, nil)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(err.Error()).Should(gomega.ContainSubstring("COPY commands that copy from local context are not yet supported"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestDockerfileCommandsWithOptions(t *testing.T) {

	// Unset `MODAL_IMAGE_BUILDER_VERSION` so that this test uses the image builder version from `EnvironmentGetOrCreate`.
	t.Setenv("MODAL_IMAGE_BUILDER_VERSION", "")
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM alpine:3.21"}))
			g.Expect(image.GetSecretIds()).To(gomega.BeEmpty())
			g.Expect(image.GetBaseImages()).To(gomega.BeEmpty())
			g.Expect(image.GetGpuConfig()).To(gomega.BeNil())
			g.Expect(req.GetForceBuild()).To(gomega.BeFalse())

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-base",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM base", "RUN echo layer1"}))
			g.Expect(image.GetSecretIds()).To(gomega.BeEmpty())
			g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
			g.Expect(image.GetBaseImages()[0].GetDockerTag()).To(gomega.Equal("base"))
			g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal("im-base"))
			g.Expect(image.GetGpuConfig()).To(gomega.BeNil())
			g.Expect(req.GetForceBuild()).To(gomega.BeFalse())

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer1",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM base", "RUN echo layer2"}))
			g.Expect(image.GetSecretIds()).To(gomega.Equal([]string{"sc-test"}))
			g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
			g.Expect(image.GetBaseImages()[0].GetDockerTag()).To(gomega.Equal("base"))
			g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal("im-layer1"))
			g.Expect(image.GetGpuConfig()).ToNot(gomega.BeNil())
			g.Expect(image.GetGpuConfig().GetType()).To(gomega.Equal(pb.GPUType(0)))
			g.Expect(image.GetGpuConfig().GetCount()).To(gomega.Equal(uint32(1)))
			g.Expect(image.GetGpuConfig().GetGpuType()).To(gomega.Equal("A100"))
			g.Expect(req.GetForceBuild()).To(gomega.BeTrue())

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer2",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			image := req.GetImage()
			g.Expect(image.GetDockerfileCommands()).To(gomega.Equal([]string{"FROM base", "RUN echo layer3"}))
			g.Expect(image.GetSecretIds()).To(gomega.BeEmpty())
			g.Expect(image.GetBaseImages()).To(gomega.HaveLen(1))
			g.Expect(image.GetBaseImages()[0].GetDockerTag()).To(gomega.Equal("base"))
			g.Expect(image.GetBaseImages()[0].GetImageId()).To(gomega.Equal("im-layer2"))
			g.Expect(image.GetGpuConfig()).To(gomega.BeNil())
			g.Expect(req.GetForceBuild()).To(gomega.BeTrue())

			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-layer3",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-dev",
				Metadata: pb.EnvironmentMetadata_builder{
					Name: "dev",
					Settings: pb.EnvironmentSettings_builder{
						ImageBuilderVersion: "2025.06",
					}.Build(),
				}.Build(),
			}.Build(), nil
		},
	)

	app := &modal.App{AppID: "ap-test"}
	secret := &modal.Secret{SecretID: "sc-test"}

	builtImage, err := mock.Images.FromRegistry("alpine:3.21", nil).
		DockerfileCommands([]string{"RUN echo layer1"}, nil).
		DockerfileCommands([]string{"RUN echo layer2"}, &modal.ImageDockerfileCommandsParams{
			Secrets:    []*modal.Secret{secret},
			GPU:        "A100",
			ForceBuild: true,
		}).
		DockerfileCommands([]string{"RUN echo layer3"}, &modal.ImageDockerfileCommandsParams{
			ForceBuild: true,
		}).
		Build(ctx, app, nil)

	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(builtImage.ImageID).To(gomega.Equal("im-layer3"))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}
