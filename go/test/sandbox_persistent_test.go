package test

import (
	"context"
	"errors"
	"io"
	"sync/atomic"
	"testing"
	"time"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/timestamppb"
)

const (
	persistentSandboxID       = "sx-z1arz3ndektsv4rrffq69g5fa"
	persistentSessionID       = "sb-01ARZ3NDEKTSV4RRFFQ69G5FA1"
	persistentSecondSessionID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FA2"
)

func TestPersistentSandboxFromIDMock(t *testing.T) {
	for _, state := range []string{"running", "paused", "terminated", "missing", "stale"} {
		t.Run(state, func(t *testing.T) {
			g := gomega.NewWithT(t)
			t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
			mock := newGRPCMockClient(t)
			ctx := t.Context()
			var calls atomic.Int32
			get := func(req *pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
				calls.Add(1)
				g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
				if state == "missing" {
					return nil, status.Error(codes.NotFound, "unknown")
				}
				metadata := pb.SxSandboxInfo_builder{AppId: "ap-lookup"}
				if state == "running" || state == "stale" {
					metadata.CurrentSandboxId = proto.String(persistentSessionID)
					metadata.Generation = 1
				}
				if state == "terminated" {
					metadata.TerminatedAt = timestamppb.New(time.Unix(0, 0))
				}
				return pb.SxSandboxGetResponse_builder{SxId: persistentSandboxID, Sandbox: metadata.Build()}.Build(), nil
			}
			grpcmock.HandleUnary(mock, "SxSandboxGet", get)
			sb, err := mock.Sandboxes.FromID(ctx, persistentSandboxID, nil)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(calls.Load()).To(gomega.BeZero())
			result, err := sb.Poll(ctx, nil)
			g.Expect(calls.Load()).To(gomega.Equal(int32(1)))
			if state == "missing" {
				g.Expect(err).To(gomega.HaveOccurred())
				g.Expect(status.Code(err)).To(gomega.Equal(codes.NotFound))
			} else {
				g.Expect(err).NotTo(gomega.HaveOccurred())
				g.Expect(sb.SandboxID).To(gomega.Equal(persistentSandboxID))
				g.Expect(err).NotTo(gomega.HaveOccurred())
				if state == "terminated" {
					g.Expect(result).NotTo(gomega.BeNil())
					_, err = sb.Wait(ctx, nil)
					g.Expect(err).NotTo(gomega.HaveOccurred())
					_, err = createSidecar(t, sb)
					g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("has been terminated")))
					g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.SandboxTerminatedError{}))
					g.Expect(sb.ExperimentalPause(ctx, nil)).To(gomega.HaveOccurred())
					g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.HaveOccurred())
				} else {
					g.Expect(result).To(gomega.BeNil())
					if state == "paused" {
						g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
						handlePersistentPause(mock, g, "")
						g.Expect(sb.ExperimentalPause(ctx, nil)).To(gomega.Succeed())
					}
					sessionID := persistentSessionID
					if state == "running" {
						grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
							g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
							g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
							return pb.SxSandboxSessionWaitStartResponse_builder{
								Sandbox: sxMetadata(persistentSessionID),
								Access:  sxAccess(1, persistentSessionID),
							}.Build(), nil
						})
					}
					if state == "stale" {
						grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
							return pb.SxSandboxSessionWaitStartResponse_builder{
								Sandbox: sxMetadata(persistentSessionID),
								Access:  sxAccess(1, persistentSessionID),
							}.Build(), nil
						})
						handleSidecarCreate(mock, g, persistentSessionID, status.Error(codes.NotFound, "task gone"))
						grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
							return pb.SxSandboxSessionWaitStartResponse_builder{
								Sandbox: pb.SxSandboxInfo_builder{Generation: 1}.Build(),
								Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
							}.Build(), nil
						})
					}
					if state != "running" {
						// When state == "paused", ExperimentalPause above already marked the handle expired.
						_, err := createSidecar(t, sb)
						var paused modal.SandboxPaused
						g.Expect(errors.As(err, &paused)).To(gomega.BeTrue())
						g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
						grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
							g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
							return pb.SxSandboxResumeResponse_builder{
								SandboxId: persistentSecondSessionID,
								Sandbox:   sxMetadata(persistentSecondSessionID),
								Access:    sxAccess(2, persistentSecondSessionID),
							}.Build(), nil
						})
						g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.Succeed())
						sessionID = persistentSecondSessionID
					}
					handleSidecarCreate(mock, g, sessionID, nil)
					sidecarID, err := createSidecar(t, sb)
					g.Expect(err).NotTo(gomega.HaveOccurred())
					g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
				}
			}
			g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
		})
	}
}

// mockPersistentSandboxCreate serves the RPCs behind creating a persistent
// Sandbox and returns the created Sandbox. The create request is recorded
// into gotCreate when non-nil.
func mockPersistentSandboxCreate(t *testing.T, g *gomega.WithT, mock *grpcmock.MockClient, params *modal.SandboxCreateParams, gotCreate **pb.SxSandboxCreateRequest) *modal.Sandbox {
	t.Helper()
	mockPersistentSandboxCreateDeps(mock)
	grpcmock.HandleUnary(mock, "SxSandboxCreate",
		func(req *pb.SxSandboxCreateRequest) (*pb.SxSandboxCreateResponse, error) {
			if gotCreate != nil {
				*gotCreate = req
			}
			return pb.SxSandboxCreateResponse_builder{
				SxId:      persistentSandboxID,
				SandboxId: persistentSessionID,
				Sandbox:   pb.SxSandboxInfo_builder{AppId: req.GetAppId(), CurrentSandboxId: proto.String(persistentSessionID), Generation: 1}.Build(),
				Access:    sxAccess(1, persistentSessionID),
			}.Build(), nil
		})

	sb, err := createPersistentSandbox(t, mock, params)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	return sb
}

// createPersistentSandbox creates a persistent Sandbox with params through mock.
func createPersistentSandbox(t *testing.T, mock *grpcmock.MockClient, params *modal.SandboxCreateParams) (*modal.Sandbox, error) {
	t.Helper()
	ctx := t.Context()
	app, err := mock.Apps.FromName(ctx, "libmodal-test", &modal.AppFromNameParams{CreateIfMissing: true})
	if err != nil {
		return nil, err
	}
	image := mock.Images.FromRegistry("alpine:3.21", nil)
	if params == nil {
		params = &modal.SandboxCreateParams{}
	}
	params.ExperimentalPersistent = true
	return mock.Sandboxes.Create(ctx, app, image, params)
}

// mockPersistentSandboxCreateDeps serves the RPCs a persistent Sandbox create
// makes before SxSandboxCreate.
func mockPersistentSandboxCreateDeps(mock *grpcmock.MockClient) {
	grpcmock.HandleUnary(mock, "AppGetOrCreate",
		func(req *pb.AppGetOrCreateRequest) (*pb.AppGetOrCreateResponse, error) {
			return pb.AppGetOrCreateResponse_builder{AppId: "ap-1"}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "EnvironmentGetOrCreate",
		func(req *pb.EnvironmentGetOrCreateRequest) (*pb.EnvironmentGetOrCreateResponse, error) {
			return pb.EnvironmentGetOrCreateResponse_builder{
				EnvironmentId: "en-1",
				Metadata:      pb.EnvironmentMetadata_builder{Name: "libmodal", Settings: pb.EnvironmentSettings_builder{ImageBuilderVersion: "2025.06"}.Build()}.Build(),
			}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "ImageGetOrCreate",
		func(req *pb.ImageGetOrCreateRequest) (*pb.ImageGetOrCreateResponse, error) {
			return pb.ImageGetOrCreateResponse_builder{
				ImageId: "im-1",
				Result:  pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS}.Build(),
			}.Build(), nil
		})
}

const persistentSidecarID = "sb-ctr-1"

// handleSidecarCreate serves one sidecar create. Sidecar create is a single RPC
// on the current session, which makes it a convenient probe for the operations
// that follow the persistent Sandbox to its running session. Tests using it set
// the sidecar create opt-out env var, so they can't run in parallel.
func handleSidecarCreate(mock *grpcmock.MockClient, g *gomega.WithT, wantSandboxID string, err error) {
	grpcmock.HandleUnary(mock, "SandboxContainerCreateV2",
		func(req *pb.SandboxContainerCreateV2Request) (*pb.SandboxContainerCreateV2Response, error) {
			g.Expect(req.GetSandboxId()).To(gomega.Equal(wantSandboxID))
			if err != nil {
				return nil, err
			}
			return pb.SandboxContainerCreateV2Response_builder{ContainerId: persistentSidecarID}.Build(), nil
		})
}

func createSidecar(t *testing.T, sb *modal.Sandbox) (string, error) {
	t.Helper()
	sidecar, err := sb.ExperimentalSidecars.Create(t.Context(), "worker", &modal.Image{ImageID: "im-1"}, nil)
	if err != nil {
		return "", err
	}
	return sidecar.ContainerID, nil
}

func TestPersistentSandboxCreateMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SxSandboxCreateRequest
	sb := mockPersistentSandboxCreate(t, g, mock, &modal.SandboxCreateParams{Command: []string{"sleep", "infinity"}}, &createReq)

	g.Expect(sb.SandboxID).To(gomega.Equal(persistentSandboxID))
	g.Expect(createReq.GetAppId()).To(gomega.Equal("ap-1"))
	def := createReq.GetDefinition()
	g.Expect(def.GetImageId()).To(gomega.Equal("im-1"))
	g.Expect(def.GetEntrypointArgs()).To(gomega.Equal([]string{"sleep", "infinity"}))
	g.Expect(def.GetTimeoutSecs()).To(gomega.Equal(uint32(60 * 60)))
	g.Expect(def.GetIdleTimeoutSecs()).To(gomega.Equal(uint32(5 * 60)))
	g.Expect(def.GetName()).To(gomega.BeEmpty())
	g.Expect(def.GetResumeOnConnect()).To(gomega.BeFalse())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateNamedMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SxSandboxCreateRequest
	mockPersistentSandboxCreate(t, g, mock, &modal.SandboxCreateParams{Name: "my-persistent"}, &createReq)
	g.Expect(createReq.GetDefinition().GetName()).To(gomega.Equal("my-persistent"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateNameTakenMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	mockPersistentSandboxCreateDeps(mock)
	grpcmock.HandleUnary(mock, "SxSandboxCreate",
		func(req *pb.SxSandboxCreateRequest) (*pb.SxSandboxCreateResponse, error) {
			return nil, status.Error(codes.AlreadyExists, `sandbox name "my-persistent" is already in use`)
		})

	_, err := createPersistentSandbox(t, mock, &modal.SandboxCreateParams{Name: "my-persistent"})
	var alreadyExists modal.AlreadyExistsError
	g.Expect(errors.As(err, &alreadyExists)).To(gomega.BeTrue(), "got %v", err)
	g.Expect(alreadyExists.Exception).To(gomega.ContainSubstring("already in use"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxTagsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()

	var createReq *pb.SxSandboxCreateRequest
	sb := mockPersistentSandboxCreate(t, g, mock, &modal.SandboxCreateParams{
		Tags: map[string]string{"team": "core", "env": "prod"},
	}, &createReq)
	sent := map[string]string{}
	for _, tag := range createReq.GetTags() {
		sent[tag.GetTagName()] = tag.GetTagValue()
	}
	g.Expect(sent).To(gomega.Equal(map[string]string{"team": "core", "env": "prod"}))

	// No resume handler is registered, so reading the tags can't resume it.
	grpcmock.HandleUnary(mock, "SxSandboxGet", func(req *pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
		g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
		return pb.SxSandboxGetResponse_builder{
			SxId:             persistentSandboxID,
			CurrentSandboxId: proto.String(persistentSessionID),
			Sandbox: pb.SxSandboxInfo_builder{
				SxId: persistentSandboxID,
				Tags: createReq.GetTags(),
			}.Build(),
		}.Build(), nil
	})
	tags, err := sb.GetTags(ctx, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(tags).To(gomega.Equal(map[string]string{"team": "core", "env": "prod"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateWithoutTagsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SxSandboxCreateRequest
	mockPersistentSandboxCreate(t, g, mock, nil, &createReq)
	g.Expect(createReq.GetTags()).To(gomega.BeEmpty())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateResumeOnConnectMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SxSandboxCreateRequest
	mockPersistentSandboxCreate(t, g, mock, &modal.SandboxCreateParams{
		EncryptedPorts:      []int{8080},
		ExperimentalOptions: map[string]any{"resume_on_connect": true},
	}, &createReq)

	def := createReq.GetDefinition()
	g.Expect(def.GetResumeOnConnect()).To(gomega.BeTrue())
	g.Expect(def.GetExperimentalOptionsV2()).NotTo(gomega.HaveKey("resume_on_connect"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateSessionTimeoutsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	var createReq *pb.SxSandboxCreateRequest
	mockPersistentSandboxCreate(t, g, mock, &modal.SandboxCreateParams{
		ExperimentalOptions: map[string]any{
			"persistent_sandbox_session_timeout":      7200,
			"persistent_sandbox_session_idle_timeout": 600,
			"enable_exit_snapshot":                    true,
		},
	}, &createReq)

	def := createReq.GetDefinition()
	g.Expect(def.GetTimeoutSecs()).To(gomega.Equal(uint32(7200)))
	g.Expect(def.GetIdleTimeoutSecs()).To(gomega.Equal(uint32(600)))
	g.Expect(def.GetExperimentalOptionsV2()).To(gomega.Equal(map[string]string{"enable_exit_snapshot": "true"}))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateRejectsInvalidSessionTimeoutsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()

	app := &modal.App{AppID: "ap-1"}
	image := mock.Images.FromRegistry("alpine:3.21", nil)
	for _, params := range []*modal.SandboxCreateParams{
		{ExperimentalPersistent: true, ExperimentalOptions: map[string]any{"persistent_sandbox_session_timeout": "3600"}},
		{ExperimentalPersistent: true, ExperimentalOptions: map[string]any{"persistent_sandbox_session_timeout": 0}},
		{ExperimentalPersistent: true, ExperimentalOptions: map[string]any{"persistent_sandbox_session_idle_timeout": time.Minute}},
		{ExperimentalPersistent: true, ExperimentalOptions: map[string]any{"persistent_sandbox_session_idle_timeout": -1}},
	} {
		_, err := mock.Sandboxes.Create(ctx, app, image, params)
		var invalid modal.InvalidError
		g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue(), "params %+v: %v", params, err)
	}
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateRequestsV2OidcSubjectMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)

	// Leave IncludeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
	var createReq *pb.SxSandboxCreateRequest
	mockPersistentSandboxCreate(t, g, mock, nil, &createReq)

	g.Expect(createReq.GetDefinition().GetOidcSubjectVersion()).To(gomega.Equal(pb.OidcSubjectVersion_OIDC_SUBJECT_VERSION_V2))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateRejectsUnsupportedOptionsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()

	app := &modal.App{AppID: "ap-1"}
	image := mock.Images.FromRegistry("alpine:3.21", nil)
	for _, params := range []*modal.SandboxCreateParams{
		{Timeout: time.Minute},
		{IdleTimeout: time.Minute},
		{GPU: "A10G"},
		{GPUs: []string{"A10G"}},
		{PTY: true},
		{ExperimentalEnableSnapshot: true},
		{Env: map[string]string{"A": "b"}},
	} {
		params.ExperimentalPersistent = true
		_, err := mock.Sandboxes.Create(ctx, app, image, params)
		var invalid modal.InvalidError
		g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue(), "params %+v: %v", params, err)
	}
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxPauseAndResumeMock(t *testing.T) {
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// Pausing stops the running session, then waits for it to stop.
	handlePersistentPause(mock, g, persistentSessionID)
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop",
		func(req *pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
			return pb.SxSandboxSessionWaitStopResponse_builder{
				Sandbox: pb.SxSandboxInfo_builder{Generation: 1}.Build(),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
			}.Build(), nil
		})
	g.Expect(sb.ExperimentalPause(ctx, &modal.SandboxExperimentalPauseParams{Wait: true})).To(gomega.Succeed())

	// Pausing a session doesn't finish the persistent Sandbox.
	grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
		return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{Generation: 1}.Build()}.Build(), nil
	})
	code, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(code).To(gomega.BeNil())

	grpcmock.HandleUnary(mock, "SxSandboxResume",
		func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
			return pb.SxSandboxResumeResponse_builder{
				SandboxId: persistentSecondSessionID,
				Sandbox:   sxMetadata(persistentSecondSessionID),
				Access:    sxAccess(2, persistentSecondSessionID),
			}.Build(), nil
		})
	g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.Succeed())

	// Operations now go to the new session; the handle's ID is unchanged.
	handleSidecarCreate(mock, g, persistentSecondSessionID, nil)
	sidecarID, err := createSidecar(t, sb)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
	g.Expect(sb.SandboxID).To(gomega.Equal(persistentSandboxID))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

// handlePersistentPause answers one pause request, which stops the given
// session, or nothing if it is empty.
func handlePersistentPause(mock *grpcmock.MockClient, g *gomega.WithT, sessionID string) {
	grpcmock.HandleUnary(mock, "SxSandboxPause", func(req *pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
		resp := pb.SxSandboxPauseResponse_builder{
			Sandbox: pb.SxSandboxInfo_builder{}.Build(),
			Stopped: pb.SxSandboxSessionStopped_builder{}.Build(),
		}.Build()
		if sessionID != "" {
			gen := sxGenForSession(sessionID)
			resp.SetSandbox(sxMetadata(sessionID))
			resp.GetSandbox().SetCurrentSessionExpired(true)
			resp.SetSandboxId(sessionID)
			resp.SetWaitStop(pb.SxSandboxSessionWait_builder{Generation: gen}.Build())
		}
		return resp, nil
	})
}

// handlePersistentGet answers one lookup with the given running session, or a
// paused persistent Sandbox if it is empty.
func handlePersistentGet(mock *grpcmock.MockClient, sessionID string) {
	grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
		return pb.SxSandboxGetResponse_builder{SxId: persistentSandboxID, Sandbox: pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(sessionID)}.Build()}.Build(), nil
	})
}

func TestPersistentSandboxPauseWaitsForSessionStartedElsewhereMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// Another handle paused and resumed the Sandbox, so a different session is running.
	handlePersistentPause(mock, g, persistentSecondSessionID)
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop",
		func(req *pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			g.Expect(req.GetGeneration()).To(gomega.Equal(int64(2)))
			return pb.SxSandboxSessionWaitStopResponse_builder{
				Sandbox: sxMetadata(persistentSecondSessionID),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: 2}.Build(),
			}.Build(), nil
		})
	g.Expect(sb.ExperimentalPause(t.Context(), &modal.SandboxExperimentalPauseParams{Wait: true})).To(gomega.Succeed())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxPauseDoesNotResumeMock(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// The default returns as soon as the pause is accepted, even when a session is draining.
	handlePersistentPause(mock, g, persistentSessionID)
	g.Expect(sb.ExperimentalPause(t.Context(), nil)).To(gomega.Succeed())
	_, err := sb.Exec(t.Context(), []string{"true"}, nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.SandboxPaused{}))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestPersistentSandboxPauseRetriesWhileStartingMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// A session is still starting, so the first attempt is turned away.
	grpcmock.HandleUnary(mock, "SxSandboxPause", func(*pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		return nil, status.Error(codes.Unavailable, "starting")
	})
	handlePersistentPause(mock, g, persistentSessionID)
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop", func(*pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
		return pb.SxSandboxSessionWaitStopResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
		}.Build(), nil
	})
	g.Expect(sb.ExperimentalPause(t.Context(), &modal.SandboxExperimentalPauseParams{Wait: true})).To(gomega.Succeed())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxExitSnapshotRequiresTerminationMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// A paused Sandbox has not exited: it is neither resumed nor asked for a snapshot.
	handlePersistentGet(mock, "")
	timeout := time.Duration(0)
	_, err := sb.ExperimentalGetExitSnapshot(t.Context(), &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.TimeoutError{}))
}

func TestPersistentSandboxExitSnapshotAfterTerminateMock(t *testing.T) {
	t.Parallel()
	for _, terminatedBy := range []string{"this handle", "another handle", "resume"} {
		t.Run(terminatedBy, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			ctx := t.Context()
			sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

			switch terminatedBy {
			case "this handle":
				// Terminating reports the last session, so no lookup is needed.
				grpcmock.HandleUnary(mock, "SxSandboxTerminate",
					func(*pb.SxSandboxTerminateRequest) (*pb.SxSandboxTerminateResponse, error) {
						return pb.SxSandboxTerminateResponse_builder{LastSessionSandboxId: proto.String(persistentSecondSessionID), Sandbox: sxTerminatedMetadata(persistentSecondSessionID)}.Build(), nil
					})
				_, err := sb.Terminate(ctx, nil)
				g.Expect(err).ToNot(gomega.HaveOccurred())
			case "resume":
				grpcmock.HandleUnary(mock, "SxSandboxResume", func(*pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
					return nil, status.Error(codes.FailedPrecondition, "terminated")
				})
				grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
					return pb.SxSandboxGetResponse_builder{Sandbox: sxTerminatedMetadata(persistentSecondSessionID)}.Build(), nil
				})
				g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.MatchError(gomega.ContainSubstring("has been terminated")))
			default:
				grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
					return pb.SxSandboxGetResponse_builder{Sandbox: sxTerminatedMetadata(persistentSecondSessionID)}.Build(), nil
				})
			}
			grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop",
				func(req *pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
					g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
					g.Expect(req.GetGeneration()).To(gomega.Equal(int64(2)))
					return pb.SxSandboxSessionWaitStopResponse_builder{
						Sandbox: sxTerminatedMetadata(persistentSecondSessionID),
						Stopped: pb.SxSandboxSessionStopped_builder{
							Generation:          2,
							ExitSnapshotImageId: proto.String("im-exit-snapshot-123"),
						}.Build(),
					}.Build(), nil
				})
			timeout := time.Duration(0)
			image, err := sb.ExperimentalGetExitSnapshot(ctx, &modal.SandboxExperimentalGetExitSnapshotParams{Timeout: &timeout})
			g.Expect(err).ToNot(gomega.HaveOccurred())
			g.Expect(image.ImageID).To(gomega.Equal("im-exit-snapshot-123"))
			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestPersistentSandboxLatePollAfterResumeMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)
	grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
		g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.Succeed())
		return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{
			CurrentSandboxId: proto.String(persistentSessionID), CurrentSessionExpired: true,
		}.Build()}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxResume", func(*pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
		return pb.SxSandboxResumeResponse_builder{
			SandboxId: persistentSecondSessionID,
			Sandbox:   sxMetadata(persistentSecondSessionID),
			Access:    sxAccess(2, persistentSecondSessionID),
		}.Build(), nil
	})
	_, err := sb.Poll(ctx, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	handleSidecarCreate(mock, g, persistentSecondSessionID, nil)
	id, err := createSidecar(t, sb)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(id).To(gomega.Equal(persistentSidecarID))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestPersistentSandboxTerminatedWithoutSessionMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)
	grpcmock.HandleUnary(mock, "SxSandboxTerminate", func(*pb.SxSandboxTerminateRequest) (*pb.SxSandboxTerminateResponse, error) {
		return pb.SxSandboxTerminateResponse_builder{Sandbox: pb.SxSandboxInfo_builder{TerminatedAt: timestamppb.Now()}.Build()}.Build(), nil
	})
	_, err := sb.Terminate(ctx, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	_, err = sb.ExperimentalGetExitSnapshot(ctx, nil)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("terminated without a session")))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestPersistentSandboxLogsDoNotResumeMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb, err := mock.Sandboxes.FromID(t.Context(), persistentSandboxID, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())

	// A paused Sandbox with no known session has no logs to read, and is not resumed for them.
	handlePersistentGet(mock, "")
	_, err = sb.Logs.Fetch(t.Context(), time.Time{}, nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
}

func TestPersistentSandboxLogsSpanSessionsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "AppFetchLogs", func(req *pb.AppFetchLogsRequest) (*pb.AppFetchLogsResponse, error) {
		g.Expect(req.GetAppId()).To(gomega.Equal("ap-1"))
		g.Expect(req.GetSandboxId()).To(gomega.Equal(persistentSandboxID))
		g.Expect(req.GetTaskId()).To(gomega.BeEmpty())
		return pb.AppFetchLogsResponse_builder{Batches: []*pb.TaskLogsBatch{
			pb.TaskLogsBatch_builder{TaskId: "ta-first-session", Items: []*pb.TaskLogs{
				pb.TaskLogs_builder{Data: "first session\n", Timestamp: float64(time.Now().Unix())}.Build(),
			}}.Build(),
		}}.Build(), nil
	})
	entries, err := sb.Logs.Tail(t.Context(), &modal.LogTailParams{Entries: 1})
	g.Expect(err).NotTo(gomega.HaveOccurred())
	var messages []string
	for entry, err := range entries {
		g.Expect(err).NotTo(gomega.HaveOccurred())
		messages = append(messages, entry.Message)
	}
	g.Expect(messages).To(gomega.Equal([]string{"first session\n"}))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestPersistentSandboxTunnelsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// Tunnels are listed for the persistent Sandbox, not its current session.
	grpcmock.HandleUnary(mock, "SxSandboxTunnelsList",
		func(req *pb.SxSandboxTunnelsListRequest) (*pb.SxSandboxTunnelsListResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			return pb.SxSandboxTunnelsListResponse_builder{
				Tunnels: []*pb.TunnelData{pb.TunnelData_builder{Host: "tunnel.modal.host", Port: 443, ContainerPort: 8080}.Build()},
			}.Build(), nil
		})
	tunnels, err := sb.Tunnels(ctx, time.Second, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(tunnels).To(gomega.HaveKeyWithValue(8080, gomega.HaveField("Host", "tunnel.modal.host")))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateConnectTokenMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// Connect tokens are created for the persistent Sandbox, not its current session.
	grpcmock.HandleUnary(mock, "SxSandboxCreateConnectToken",
		func(req *pb.SxSandboxCreateConnectTokenRequest) (*pb.SxSandboxCreateConnectTokenResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			g.Expect(req.GetPort()).To(gomega.Equal(uint32(3000)))
			g.Expect(req.GetUserMetadata()).To(gomega.Equal("alice"))
			return pb.SxSandboxCreateConnectTokenResponse_builder{Url: "https://a-1-abcde.modal.host", Token: "tok"}.Build(), nil
		})
	creds, err := sb.CreateConnectToken(ctx, &modal.SandboxCreateConnectTokenParams{Port: 3000, UserMetadata: "alice"})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(creds.URL).To(gomega.Equal("https://a-1-abcde.modal.host"))
	g.Expect(creds.Token).To(gomega.Equal("tok"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxRequiresExplicitResumeMock(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
	mock := newGRPCMockClient(t)
	var req *pb.SxSandboxCreateRequest
	sb := mockPersistentSandboxCreate(t, g, mock, nil, &req)

	handleSidecarCreate(mock, g, persistentSessionID, status.Error(codes.NotFound, "sandbox not found"))
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart",
		func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
			return pb.SxSandboxSessionWaitStartResponse_builder{
				Sandbox: sxMetadata(persistentSessionID),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
			}.Build(), nil
		})
	_, err := createSidecar(t, sb)
	var paused modal.SandboxPaused
	g.Expect(errors.As(err, &paused)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())

	grpcmock.HandleUnary(mock, "SxSandboxResume",
		func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
			g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
			return nil, status.Error(codes.Unavailable, "still pausing")
		})
	grpcmock.HandleUnary(mock, "SxSandboxResume",
		func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
			g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
			return pb.SxSandboxResumeResponse_builder{
				SandboxId: persistentSecondSessionID,
				Sandbox:   sxMetadata(persistentSecondSessionID),
				Access:    sxAccess(2, persistentSecondSessionID),
			}.Build(), nil
		})
	handleSidecarCreate(mock, g, persistentSecondSessionID, nil)

	g.Expect(sb.ExperimentalResume(t.Context(), nil)).To(gomega.Succeed())
	sidecarID, err := createSidecar(t, sb)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxStaleHandleRequiresExplicitResumeMock(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	handleSidecarCreate(mock, g, persistentSessionID, status.Error(codes.NotFound, "sandbox not found"))
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart",
		func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
			return pb.SxSandboxSessionWaitStartResponse_builder{
				Sandbox: sxMetadata(persistentSecondSessionID),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
			}.Build(), nil
		})
	_, err := createSidecar(t, sb)
	var paused modal.SandboxPaused
	g.Expect(errors.As(err, &paused)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxImplicitResumeAgainMock(t *testing.T) {
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)
	// Another caller pauses each session before the operation reaches it.
	sessions := []string{persistentSessionID, persistentSecondSessionID, "sb-v2-third"}
	for i, session := range sessions[:2] {
		gen := int64(i + 1)
		next := sessions[i+1]
		handleSidecarCreate(mock, g, session, status.Errorf(codes.FailedPrecondition, "sandbox %s has already finished", session))
		grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
			return pb.SxSandboxSessionWaitStartResponse_builder{
				Sandbox: pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(session), Generation: gen}.Build(),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: gen}.Build(),
			}.Build(), nil
		})
		grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
			g.Expect(req.GetAfterGeneration()).To(gomega.Equal(gen))
			return pb.SxSandboxResumeResponse_builder{
				SandboxId: next,
				Sandbox:   pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(next), Generation: gen + 1}.Build(),
				Access:    sxAccess(gen+1, next),
			}.Build(), nil
		})
	}
	handleSidecarCreate(mock, g, sessions[2], nil)

	sidecarID, err := createSidecar(t, sb)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestPersistentSandboxImplicitResumeMock(t *testing.T) {
	for _, scenario := range []string{"sessionless", "stale", "retry fails"} {
		t.Run(scenario, func(t *testing.T) {
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			stopped := status.Error(codes.NotFound, "sandbox not found")
			var sb *modal.Sandbox
			if scenario == "sessionless" {
				var err error
				sb, err = mock.Sandboxes.FromID(t.Context(), persistentSandboxID, nil)
				g.Expect(err).NotTo(gomega.HaveOccurred())
				grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
					return pb.SxSandboxSessionWaitStartResponse_builder{
						Sandbox: pb.SxSandboxInfo_builder{Generation: 1}.Build(),
						Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
					}.Build(), nil
				})
			} else {
				sb = mockPersistentSandboxCreate(t, g, mock, nil, nil)
				handleSidecarCreate(mock, g, persistentSessionID, status.Errorf(codes.FailedPrecondition, "sandbox %s has already finished", persistentSessionID))
				grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
					return pb.SxSandboxSessionWaitStartResponse_builder{
						Sandbox: sxMetadata(persistentSessionID),
						Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
					}.Build(), nil
				})
			}
			grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
				g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
				g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
				return pb.SxSandboxResumeResponse_builder{
					SandboxId: persistentSecondSessionID,
					Sandbox:   sxMetadata(persistentSecondSessionID),
					Access:    sxAccess(2, persistentSecondSessionID),
				}.Build(), nil
			})
			if scenario == "retry fails" {
				handleSidecarCreate(mock, g, persistentSecondSessionID, stopped)
				grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
					return pb.SxSandboxSessionWaitStartResponse_builder{
						Sandbox: sxMetadata(persistentSecondSessionID),
						Access:  sxAccess(2, persistentSecondSessionID),
					}.Build(), nil
				})
			} else {
				handleSidecarCreate(mock, g, persistentSecondSessionID, nil)
			}

			sidecarID, err := createSidecar(t, sb)
			if scenario == "retry fails" {
				g.Expect(err).To(gomega.MatchError(stopped))
			} else {
				g.Expect(err).NotTo(gomega.HaveOccurred())
				g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
			}
			g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
		})
	}
}

func TestPersistentSandboxDoesNotRetryOnRunningSessionMock(t *testing.T) {
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	// The failure wasn't caused by the session having stopped, so it surfaces.
	handleSidecarCreate(mock, g, persistentSessionID, status.Error(codes.NotFound, "boom"))
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart",
		func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
			return pb.SxSandboxSessionWaitStartResponse_builder{
				Sandbox: sxMetadata(persistentSessionID),
				Access:  sxAccess(1, persistentSessionID),
			}.Build(), nil
		})

	_, err := createSidecar(t, sb)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("boom")))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxTerminateMock(t *testing.T) {
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
		return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(persistentSessionID)}.Build()}.Build(), nil
	})
	code, err := sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(code).To(gomega.BeNil())

	grpcmock.HandleUnary(mock, "SxSandboxTerminate",
		func(req *pb.SxSandboxTerminateRequest) (*pb.SxSandboxTerminateResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			return pb.SxSandboxTerminateResponse_builder{Sandbox: sxTerminatedMetadata("")}.Build(), nil
		})
	exitCode, err := sb.Terminate(ctx, &modal.SandboxTerminateParams{Wait: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(137))

	code, err = sb.Poll(ctx, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(code).To(gomega.HaveValue(gomega.Equal(137)))

	// Operations fail without a request to the last session.
	var terminated modal.SandboxTerminatedError
	_, err = createSidecar(t, sb)
	g.Expect(errors.As(err, &terminated)).To(gomega.BeTrue())

	g.Expect(errors.As(sb.ExperimentalResume(ctx, nil), &terminated)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxExternalTerminationMock(t *testing.T) {
	for _, sessionID := range []string{persistentSessionID, ""} {
		for _, operation := range []string{"poll", "wait"} {
			t.Run(sessionID+"/"+operation, func(t *testing.T) {
				t.Parallel()
				g := gomega.NewWithT(t)
				mock := newGRPCMockClient(t)
				ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
				defer cancel()
				get := func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
					return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(sessionID)}.Build()}.Build(), nil
				}
				sandboxA, err := mock.Sandboxes.FromID(ctx, persistentSandboxID, nil)
				g.Expect(err).NotTo(gomega.HaveOccurred())
				sandboxB, err := mock.Sandboxes.FromID(ctx, persistentSandboxID, nil)
				g.Expect(err).NotTo(gomega.HaveOccurred())
				grpcmock.HandleUnary(mock, "SxSandboxTerminate", func(*pb.SxSandboxTerminateRequest) (*pb.SxSandboxTerminateResponse, error) {
					return pb.SxSandboxTerminateResponse_builder{Sandbox: sxTerminatedMetadata("")}.Build(), nil
				})
				if operation == "poll" {
					grpcmock.HandleUnary(mock, "SxSandboxGet", get)
					code, err := sandboxB.Poll(ctx, nil)
					g.Expect(err).NotTo(gomega.HaveOccurred())
					g.Expect(code).To(gomega.BeNil())
					_, err = sandboxA.Terminate(ctx, nil)
					g.Expect(err).NotTo(gomega.HaveOccurred())
				} else {
					grpcmock.HandleUnary(mock, "SxSandboxGet", func(req *pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
						_, err := sandboxA.Terminate(ctx, nil)
						g.Expect(err).NotTo(gomega.HaveOccurred())
						return get(req)
					})
				}
				grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
					return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{TerminatedAt: timestamppb.New(time.Unix(0, 0))}.Build()}.Build(), nil
				})
				if operation == "wait" {
					code, err := sandboxB.Wait(ctx, nil)
					g.Expect(err).NotTo(gomega.HaveOccurred())
					g.Expect(code).To(gomega.Equal(137))
				}
				code, err := sandboxB.Poll(ctx, nil)
				g.Expect(err).NotTo(gomega.HaveOccurred())
				g.Expect(code).To(gomega.HaveValue(gomega.Equal(137)))
				code, err = sandboxB.Poll(ctx, nil)
				g.Expect(err).NotTo(gomega.HaveOccurred())
				g.Expect(code).To(gomega.HaveValue(gomega.Equal(137)))
				g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
			})
		}
	}
}

func TestPersistentSandboxRefreshErrorMock(t *testing.T) {
	for _, operation := range []string{"poll", "wait", "cancel"} {
		t.Run(operation, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			sandbox := mockPersistentSandboxCreate(t, g, mock, nil, nil)
			wantErr := status.Error(codes.NotFound, "unknown")
			grpcmock.HandleUnary(mock, "SxSandboxGet", func(*pb.SxSandboxGetRequest) (*pb.SxSandboxGetResponse, error) {
				if operation == "cancel" {
					cancel()
					return pb.SxSandboxGetResponse_builder{Sandbox: pb.SxSandboxInfo_builder{}.Build()}.Build(), nil
				}
				return nil, wantErr
			})
			var err error
			if operation == "poll" {
				_, err = sandbox.Poll(ctx, nil)
			} else {
				_, err = sandbox.Wait(ctx, nil)
			}
			if operation == "cancel" {
				g.Expect(err).To(gomega.MatchError(context.Canceled))
			} else {
				g.Expect(err).To(gomega.MatchError(wantErr))
			}
			g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
		})
	}
}

func TestPersistentSandboxDetachedStreamsMock(t *testing.T) {
	for _, streamName := range []string{"stdin", "stdinClose", "stdout", "stderr"} {
		t.Run(streamName, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			sandbox, err := mock.Sandboxes.FromID(t.Context(), persistentSandboxID, nil)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(sandbox.Detach()).To(gomega.Succeed())
			switch streamName {
			case "stdin":
				_, err = sandbox.Stdin.Write([]byte("hello"))
			case "stdinClose":
				err = sandbox.Stdin.Close()
			case "stdout":
				_, err = io.ReadAll(sandbox.Stdout)
			case "stderr":
				_, err = io.ReadAll(sandbox.Stderr)
			}
			g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.ClientClosedError{}))
			g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
		})
	}
}

func TestPersistentSandboxStdioUnsupportedMock(t *testing.T) {
	for _, streamName := range []string{"stdin", "stdinClose", "stdout", "stderr"} {
		t.Run(streamName, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)
			sandbox, err := mock.Sandboxes.FromID(t.Context(), persistentSandboxID, nil)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			switch streamName {
			case "stdin":
				_, err = sandbox.Stdin.Write([]byte("hello"))
			case "stdinClose":
				err = sandbox.Stdin.Close()
			case "stdout":
				_, err = io.ReadAll(sandbox.Stdout)
			case "stderr":
				_, err = io.ReadAll(sandbox.Stderr)
			}
			var invalid modal.InvalidError
			g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
			g.Expect(invalid.Exception).To(gomega.ContainSubstring("persistent Sandboxes"))
			g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
		})
	}
}

func TestPersistentSandboxUnsupportedOperationsMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	var invalid modal.InvalidError
	err := sb.SetTags(ctx, map[string]string{"k": "v"}, nil)
	g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
	g.Expect(err.Error()).To(gomega.ContainSubstring("tags of a persistent Sandbox can't be changed"))
	g.Expect(errors.As(sb.ExperimentalSetName(ctx, "name", nil), &invalid)).To(gomega.BeTrue())
	_, err = sb.ExperimentalSnapshot(ctx, nil)
	g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
	_, err = sb.Status(ctx, nil)
	g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
	g.Expect(errors.As(sb.MountImage(ctx, "/mnt", nil, nil), &invalid)).To(gomega.BeTrue())
	g.Expect(errors.As(sb.UnmountImage(ctx, "/mnt", nil), &invalid)).To(gomega.BeTrue())
	g.Expect(errors.As(sb.UpdateNetworkPolicy(ctx, &modal.SandboxUpdateNetworkPolicyParams{ //nolint:staticcheck // tests the deprecated method
		OutboundCIDRAllowlist:   &modal.Allowlist{},
		OutboundDomainAllowlist: &modal.Allowlist{},
	}), &invalid)).To(gomega.BeTrue())
	g.Expect(errors.As(sb.SetOutboundPolicy(ctx, &modal.OutboundPolicy{
		Routes: []modal.OutboundRoute{modal.OutboundRouteAny{}},
	}), &invalid)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPauseResumeRequirePersistentSandboxMock(t *testing.T) {
	const v1SandboxID = "sb-nGEijt9WbBMlGrsPH9FOaC"
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()

	for _, id := range []string{v1SandboxID, "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"} {
		sb, err := mock.Sandboxes.FromID(ctx, id, nil)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		var invalid modal.InvalidError
		g.Expect(errors.As(sb.ExperimentalPause(ctx, nil), &invalid)).To(gomega.BeTrue())
		g.Expect(errors.As(sb.ExperimentalResume(ctx, nil), &invalid)).To(gomega.BeTrue())
	}
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxExecReportsStoppedSessionItCannotReachMock(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb, err := mock.Sandboxes.FromID(ctx, persistentSandboxID, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())

	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart",
		func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
			g.Expect(req.GetSxId()).To(gomega.Equal(persistentSandboxID))
			return pb.SxSandboxSessionWaitStartResponse_builder{
				Sandbox: sxMetadata(persistentSessionID),
				Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
			}.Build(), nil
		})
	_, err = sb.Exec(ctx, []string{"echo", "hello"}, nil)
	var paused modal.SandboxPaused
	g.Expect(errors.As(err, &paused)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreatePollsWaitStartMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	mockPersistentSandboxCreateDeps(mock)
	pollMs := uint32(1)
	grpcmock.HandleUnary(mock, "SxSandboxCreate", func(req *pb.SxSandboxCreateRequest) (*pb.SxSandboxCreateResponse, error) {
		return pb.SxSandboxCreateResponse_builder{
			SxId:      persistentSandboxID,
			Sandbox:   pb.SxSandboxInfo_builder{AppId: req.GetAppId(), Generation: 1}.Build(),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
		g.Expect(req.GetWaitUntilReady()).To(gomega.BeFalse())
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox:   pb.SxSandboxInfo_builder{Generation: 1}.Build(),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Access:  sxAccess(1, persistentSessionID),
		}.Build(), nil
	})
	sb, err := createPersistentSandbox(t, mock, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	handleSidecarCreate(mock, g, persistentSessionID, nil)
	sidecarID, err := createSidecar(t, sb)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxResumeWaitResumeAndWaitStartMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)
	pollMs := uint32(1)

	grpcmock.HandleUnary(mock, "SxSandboxPause", func(*pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		return pb.SxSandboxPauseResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
		}.Build(), nil
	})
	g.Expect(sb.ExperimentalPause(ctx, &modal.SandboxExperimentalPauseParams{Wait: true})).To(gomega.Succeed())

	grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
		g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
		return pb.SxSandboxResumeResponse_builder{
			Sandbox:    pb.SxSandboxInfo_builder{Generation: 1}.Build(),
			WaitResume: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
		g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(1)))
		return pb.SxSandboxResumeResponse_builder{
			Sandbox:   pb.SxSandboxInfo_builder{Generation: 2}.Build(),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 2, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		g.Expect(req.GetGeneration()).To(gomega.Equal(int64(2)))
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: sxMetadata(persistentSecondSessionID),
			Access:  sxAccess(2, persistentSecondSessionID),
		}.Build(), nil
	})
	g.Expect(sb.ExperimentalResume(ctx, nil)).To(gomega.Succeed())
	handleSidecarCreate(mock, g, persistentSecondSessionID, nil)
	sidecarID, err := createSidecar(t, sb)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(sidecarID).To(gomega.Equal(persistentSidecarID))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxWaitUntilReadyUsesSXWaitStartMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)
	pollMs := uint32(1)

	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
		g.Expect(req.GetWaitUntilReady()).To(gomega.BeTrue())
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox:   sxMetadata(persistentSessionID),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(req *pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		g.Expect(req.GetGeneration()).To(gomega.Equal(int64(1)))
		g.Expect(req.GetWaitUntilReady()).To(gomega.BeTrue())
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Access:  sxAccess(1, persistentSessionID),
		}.Build(), nil
	})
	g.Expect(sb.WaitUntilReady(ctx, 10*time.Second, nil)).To(gomega.Succeed())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxExitSnapshotErrorMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxTerminate", func(*pb.SxSandboxTerminateRequest) (*pb.SxSandboxTerminateResponse, error) {
		return pb.SxSandboxTerminateResponse_builder{Sandbox: sxTerminatedMetadata(persistentSessionID)}.Build(), nil
	})
	_, err := sb.Terminate(ctx, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop", func(*pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
		return pb.SxSandboxSessionWaitStopResponse_builder{
			Sandbox: sxTerminatedMetadata(persistentSessionID),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1, Error: proto.String("snapshot failed on worker")}.Build(),
		}.Build(), nil
	})
	_, err = sb.ExperimentalGetExitSnapshot(ctx, nil)
	var snapErr modal.SnapshotCreationError
	g.Expect(errors.As(err, &snapErr)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxCreateKeepsHandleWhenGen1StoppedMock(t *testing.T) {
	t.Setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	mockPersistentSandboxCreateDeps(mock)
	pollMs := uint32(1)
	grpcmock.HandleUnary(mock, "SxSandboxCreate", func(*pb.SxSandboxCreateRequest) (*pb.SxSandboxCreateResponse, error) {
		return pb.SxSandboxCreateResponse_builder{
			SxId:      persistentSandboxID,
			Sandbox:   pb.SxSandboxInfo_builder{Generation: 1}.Build(),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: &pollMs}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: pb.SxSandboxInfo_builder{Generation: 1}.Build(),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
		}.Build(), nil
	})
	app, err := mock.Apps.FromName(ctx, "test-app", &modal.AppFromNameParams{CreateIfMissing: true})
	g.Expect(err).NotTo(gomega.HaveOccurred())
	sb, err := mock.Sandboxes.Create(ctx, app, mock.Images.FromRegistry("debian:12", nil), &modal.SandboxCreateParams{
		ExperimentalPersistent: true,
	})
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(sb.SandboxID).To(gomega.Equal(persistentSandboxID))
	_, err = createSidecar(t, sb)
	var paused modal.SandboxPaused
	g.Expect(errors.As(err, &paused)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxPauseWaitSurfacesStoppedErrorMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxPause", func(*pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		return pb.SxSandboxPauseResponse_builder{
			Sandbox:  sxMetadata(persistentSessionID),
			WaitStop: pb.SxSandboxSessionWait_builder{Generation: 1}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStop", func(*pb.SxSandboxSessionWaitStopRequest) (*pb.SxSandboxSessionWaitStopResponse, error) {
		return pb.SxSandboxSessionWaitStopResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1, Error: proto.String("pause snapshot failed")}.Build(),
		}.Build(), nil
	})
	err := sb.ExperimentalPause(ctx, &modal.SandboxExperimentalPauseParams{Wait: true})
	var remoteErr modal.RemoteError
	g.Expect(errors.As(err, &remoteErr)).To(gomega.BeTrue())
	g.Expect(remoteErr.Exception).To(gomega.ContainSubstring("pause snapshot failed"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxWaitStartSurfacesStoppedErrorWithoutImplicitResumeMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxPause", func(*pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		return pb.SxSandboxPauseResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 1}.Build(),
		}.Build(), nil
	})
	g.Expect(sb.ExperimentalPause(ctx, nil)).To(gomega.Succeed())
	grpcmock.HandleUnary(mock, "SxSandboxResume", func(*pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
		return pb.SxSandboxResumeResponse_builder{
			Sandbox:   pb.SxSandboxInfo_builder{Generation: 2}.Build(),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 2}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: pb.SxSandboxInfo_builder{Generation: 2}.Build(),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 2, Error: proto.String("quota exceeded")}.Build(),
		}.Build(), nil
	})
	_, err := createSidecar(t, sb)
	var remoteErr modal.RemoteError
	g.Expect(errors.As(err, &remoteErr)).To(gomega.BeTrue())
	g.Expect(remoteErr.Exception).To(gomega.ContainSubstring("quota exceeded"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxSessionErrorSurfacesFailedPreconditionMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	handleSidecarCreate(mock, g, persistentSessionID, status.Error(codes.Unavailable, "router gone"))
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return nil, status.Error(codes.FailedPrecondition, "session failed unexpectedly")
	})
	_, err := createSidecar(t, sb)
	var conflictErr modal.ConflictError
	g.Expect(errors.As(err, &conflictErr)).To(gomega.BeTrue())
	g.Expect(conflictErr.Exception).To(gomega.ContainSubstring("session failed unexpectedly"))
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxWaitStartRetriesTransientAndTimesOutAtDeadlineMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return nil, status.Error(codes.Unavailable, "transient spanner hiccup")
	})
	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: sxMetadata(persistentSessionID),
			Access:  sxAccess(1, persistentSessionID),
		}.Build(), nil
	})
	g.Expect(sb.WaitUntilReady(ctx, 5*time.Second, nil)).To(gomega.Succeed())

	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		time.Sleep(150 * time.Millisecond)
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox:   sxMetadata(persistentSessionID),
			WaitStart: pb.SxSandboxSessionWait_builder{Generation: 1, PollAfterMs: proto.Uint32(500)}.Build(),
		}.Build(), nil
	})
	err := sb.WaitUntilReady(ctx, 50*time.Millisecond, nil)
	var timeoutErr modal.TimeoutError
	g.Expect(errors.As(err, &timeoutErr)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxColdAttachIgnoresStaleRefusedResumeErrorMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()

	sb, err := mock.Sandboxes.FromID(ctx, persistentSandboxID, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	grpcmock.HandleUnary(mock, "SxSandboxSessionWaitStart", func(*pb.SxSandboxSessionWaitStartRequest) (*pb.SxSandboxSessionWaitStartResponse, error) {
		return pb.SxSandboxSessionWaitStartResponse_builder{
			Sandbox: pb.SxSandboxInfo_builder{Generation: 2}.Build(),
			Stopped: pb.SxSandboxSessionStopped_builder{Generation: 2, Error: proto.String("earlier spend limit exceeded")}.Build(),
		}.Build(), nil
	})
	grpcmock.HandleUnary(mock, "SxSandboxResume", func(req *pb.SxSandboxResumeRequest) (*pb.SxSandboxResumeResponse, error) {
		g.Expect(req.GetAfterGeneration()).To(gomega.Equal(int64(2)))
		return pb.SxSandboxResumeResponse_builder{
			Sandbox: pb.SxSandboxInfo_builder{Generation: 3}.Build(),
			Access:  sxAccess(3, persistentSecondSessionID),
		}.Build(), nil
	})
	handleSidecarCreate(mock, g, persistentSecondSessionID, nil)
	_, err = createSidecar(t, sb)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestPersistentSandboxRejectsUnsetOutcomesMock(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	ctx := t.Context()
	sb := mockPersistentSandboxCreate(t, g, mock, nil, nil)

	grpcmock.HandleUnary(mock, "SxSandboxPause", func(*pb.SxSandboxPauseRequest) (*pb.SxSandboxPauseResponse, error) {
		return pb.SxSandboxPauseResponse_builder{Sandbox: sxMetadata(persistentSessionID)}.Build(), nil
	})
	err := sb.ExperimentalPause(ctx, &modal.SandboxExperimentalPauseParams{Wait: true})
	var execErr modal.ExecutionError
	g.Expect(errors.As(err, &execErr)).To(gomega.BeTrue())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func sxGenForSession(sessionID string) int64 {
	switch sessionID {
	case persistentSecondSessionID:
		return 2
	case persistentSessionID:
		return 1
	case "":
		return 0
	default:
		return 1
	}
}

func sxAccess(gen int64, sessionID string) *pb.SxSandboxSessionAccess {
	return pb.SxSandboxSessionAccess_builder{
		Generation: gen,
		SbId:       sessionID,
		TaskId:     "ta-" + sessionID,
		CommandRouterAccess: pb.CommandRouterAccess_builder{
			Url: "https://router.modal.host",
			Jwt: "jwt-token",
		}.Build(),
	}.Build()
}

func sxMetadata(sessionID string) *pb.SxSandboxInfo {
	return pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(sessionID), Generation: sxGenForSession(sessionID)}.Build()
}

func sxTerminatedMetadata(sessionID string) *pb.SxSandboxInfo {
	return pb.SxSandboxInfo_builder{CurrentSandboxId: proto.String(sessionID), Generation: sxGenForSession(sessionID), TerminatedAt: timestamppb.Now()}.Build()
}
