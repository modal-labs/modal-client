package modal

import (
	"bytes"
	"context"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/anypb"
)

type tlsBlobServer struct {
	pb.UnimplementedModalClientServer
	blobURL string
}

func (s tlsBlobServer) BlobGet(context.Context, *pb.BlobGetRequest) (*pb.BlobGetResponse, error) {
	return pb.BlobGetResponse_builder{DownloadUrl: s.blobURL}.Build(), nil
}

func (s tlsBlobServer) BlobCreate(context.Context, *pb.BlobCreateRequest) (*pb.BlobCreateResponse, error) {
	return pb.BlobCreateResponse_builder{BlobId: "bl-local", UploadUrl: &s.blobURL}.Build(), nil
}

func TestExtraCATrust(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_EXTRA_CA_CERT_FILE", "")
	t.Setenv("MODAL_EXTRA_CA_CERT_DIR", "")
	t.Setenv(sandboxEgressCAFileEnv, "")

	httpServer := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPut {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		_, _ = io.WriteString(w, "blob contents")
	}))
	t.Cleanup(httpServer.Close)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	g.Expect(err).NotTo(gomega.HaveOccurred())
	t.Setenv("MODAL_SERVER_URL", "https://"+listener.Addr().String())
	grpcServer := grpc.NewServer(grpc.Creds(credentials.NewServerTLSFromCert(&httpServer.TLS.Certificates[0])))
	pb.RegisterModalClientServer(grpcServer, tlsBlobServer{blobURL: httpServer.URL})
	go func() { _ = grpcServer.Serve(listener) }()
	t.Cleanup(grpcServer.Stop)

	dir := t.TempDir()
	certFile := filepath.Join(dir, "ca.pem")
	cert := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: httpServer.Certificate().Raw})
	g.Expect(os.WriteFile(certFile, cert, 0o600)).To(gomega.Succeed())
	g.Expect(os.WriteFile(filepath.Join(dir, "1234abcd.0"), cert, 0o600)).To(gomega.Succeed())

	for _, tc := range []struct {
		name, file, dir, egressFile string
		trusted                     bool
		fromProfile                 bool
	}{
		{name: "defaults"},
		{name: "missing", file: filepath.Join(dir, "missing")},
		{name: "file", file: certFile, trusted: true},
		{name: "directory", dir: dir, trusted: true},
		{name: "both", file: certFile, dir: dir, trusted: true},
		{name: "profile", file: certFile, dir: dir, trusted: true, fromProfile: true},
		{name: "sandbox egress", egressFile: certFile, trusted: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := gomega.NewWithT(t)
			t.Setenv(sandboxEgressCAFileEnv, tc.egressFile)
			raw := rawProfile{ServerURL: "https://" + listener.Addr().String()}
			if tc.fromProfile {
				for _, key := range []string{"MODAL_EXTRA_CA_CERT_FILE", "MODAL_EXTRA_CA_CERT_DIR"} {
					t.Setenv(key, "")
					g.Expect(os.Unsetenv(key)).To(gomega.Succeed())
				}
				raw.ExtraCACertFile, raw.ExtraCACertDir = tc.file, tc.dir
			} else {
				t.Setenv("MODAL_EXTRA_CA_CERT_FILE", tc.file)
				t.Setenv("MODAL_EXTRA_CA_CERT_DIR", tc.dir)
			}
			var logs bytes.Buffer
			logger := slog.New(slog.NewTextHandler(&logs, nil))
			profile := getProfile("test", config{"test": raw})
			client := &Client{anonymous: true, logger: logger, serverWarningLogger: newServerWarningLogger(logger)}
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			conn, stub, err := newClient(ctx, profile, client, nil, nil)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			defer func() { _ = conn.Close() }()
			if !tc.trusted {
				g.Expect(conn.Invoke(ctx, pb.ModalClient_BlobGet_FullMethodName, &pb.BlobGetRequest{}, &pb.BlobGetResponse{})).
					To(gomega.MatchError(gomega.ContainSubstring("certificate signed by unknown authority")))
				if tc.file != "" {
					g.Expect(logs.String()).To(gomega.ContainSubstring("Ignoring MODAL_EXTRA_CA_CERT_FILE"))
				}
				return
			}
			target := blobTarget{cpClient: stub}
			_, err = blobDownload(ctx, target, logger, profile, "fp-out:0")
			g.Expect(err).To(gomega.MatchError("cannot download function blob fp-out:0 without function context"))
			data, err := blobDownload(ctx, target, logger, profile, "bl-local")
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(string(data)).To(gomega.Equal("blob contents"))
			blobID, err := blobUpload(ctx, target, logger, profile, data)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(blobID).To(gomega.Equal("bl-local"))
		})
	}
}

func TestClientWithLogger(t *testing.T) {
	g := gomega.NewWithT(t)

	r, w, err := os.Pipe()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	logger := slog.New(slog.NewTextHandler(w, &slog.HandlerOptions{Level: slog.LevelDebug}))
	g.Expect(logger).NotTo(gomega.BeNil())

	client, err := NewClientWithOptions(&ClientParams{Logger: logger})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(client).NotTo(gomega.BeNil())

	err = w.Close()
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	output, err := io.ReadAll(r)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(output).To(gomega.ContainSubstring("Initializing Modal client"))
	g.Expect(output).To(gomega.ContainSubstring("Modal client initialized successfully"))
}

func TestInjectRequiredHeadersWithOAuthCredentials(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	c := &Client{
		profile: Profile{
			OAuthRefreshToken: "refresh-token",
			OAuthClientID:     "oc-client-id",
		},
		sdkVersion: "test-version",
	}

	_, err := injectRequiredHeaders(context.Background(), c, "api.modal.com")
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("JWT key must be configured")))
}

func TestValidateProfileCredentials(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                        string
		profile                     Profile
		hasExplicitOAuthCredentials bool
		message                     string
	}{
		{
			name:    "incomplete OAuth credentials",
			profile: Profile{OAuthRefreshToken: "refresh-token"},
			message: "JWT key must be configured",
		},
		{
			name: "complete OAuth JWT credentials",
			profile: Profile{
				OAuthRefreshToken: "refresh-token",
				OAuthClientID:     "oc-client-id",
				OAuthJWTKey:       "unused-here",
			},
		},
		{
			name: "empty OAuth refresh token",
			profile: Profile{
				OAuthClientID: "oc-client-id",
				OAuthJWTKey:   "private-key",
			},
			message: "JWT key must be configured",
		},
		{
			name: "mixed credentials",
			profile: Profile{
				TokenID:           "ak-token-id",
				TokenSecret:       "as-token-secret",
				OAuthRefreshToken: "refresh-token",
				OAuthClientID:     "oc-client-id",
				OAuthJWTKey:       "private-key",
			},
			message: "can't be combined: Modal token, OAuth",
		},
		{
			name: "access token",
			profile: Profile{
				AccessToken: "federated-token",
			},
		},
		{
			name: "access token mixed with token credentials",
			profile: Profile{
				TokenID:     "ak-token-id",
				TokenSecret: "as-token-secret",
				AccessToken: "federated-token",
			},
			message: "can't be combined: Modal token, access token",
		},
		{
			name: "explicit empty OAuth credentials with token profile",
			profile: Profile{
				TokenID:     "ak-token-id",
				TokenSecret: "as-token-secret",
			},
			hasExplicitOAuthCredentials: true,
			message:                     "can't be combined: Modal token, OAuth",
		},
		{
			name:                        "explicit empty OAuth credentials",
			hasExplicitOAuthCredentials: true,
			message:                     "JWT key must be configured",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			err := validateProfileCredentials(test.profile, test.hasExplicitOAuthCredentials)
			if test.message == "" {
				g.Expect(err).ShouldNot(gomega.HaveOccurred())
			} else {
				g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring(test.message)))
			}
		})
	}
}

func TestExplicitAccessTokenReplacesProfileCredentials(t *testing.T) {
	t.Setenv("MODAL_TOKEN_ID", "ak-from-env")
	t.Setenv("MODAL_TOKEN_SECRET", "as-from-env")
	t.Setenv("MODAL_OAUTH_REFRESH_TOKEN", "refresh-from-env")

	g := gomega.NewWithT(t)
	client, err := NewClientWithOptions(&ClientParams{
		AccessToken:        "federated-token",
		ControlPlaneClient: stubModalClient{},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer client.Close()

	g.Expect(client.profile.AccessToken).To(gomega.Equal("federated-token"))
	g.Expect(client.profile.TokenID).To(gomega.BeEmpty())
	g.Expect(client.profile.TokenSecret).To(gomega.BeEmpty())
	g.Expect(client.profile.OAuthRefreshToken).To(gomega.BeEmpty())
}

func TestExplicitCredentialsCannotBeCombined(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	_, err := NewClientWithOptions(&ClientParams{
		TokenID:     "ak-token-id",
		AccessToken: "federated-token",
	})
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("can't be combined: Modal token, access token")))
}

type stubModalClient struct {
	pb.ModalClientClient
}

func TestExplicitOAuthCredentialsDoNotBackfillFromProfile(t *testing.T) {
	t.Setenv("MODAL_OAUTH_REFRESH_TOKEN", "profile-refresh-token")
	t.Setenv("MODAL_OAUTH_CLIENT_ID", "profile-client-id")
	t.Setenv("MODAL_OAUTH_JWT_KEY", "profile-jwt-key")

	for _, test := range []struct {
		name        string
		credentials *OAuthCredentialsParams
	}{
		{name: "all empty", credentials: &OAuthCredentialsParams{}},
		{name: "partial", credentials: &OAuthCredentialsParams{RefreshToken: "explicit-refresh-token"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			g := gomega.NewWithT(t)
			_, err := NewClientWithOptions(&ClientParams{OAuthCredentials: test.credentials})
			g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("JWT key must be configured")))
		})
	}
}

func TestClientWithCustomInterceptors(t *testing.T) {
	g := gomega.NewWithT(t)

	var firstCalled, secondCalled bool
	var firstMethod, secondMethod string
	var mu sync.Mutex

	firstInterceptor := func(
		ctx context.Context,
		method string,
		req, reply any,
		cc *grpc.ClientConn,
		invoker grpc.UnaryInvoker,
		opts ...grpc.CallOption,
	) error {
		mu.Lock()
		firstCalled = true
		firstMethod = method
		mu.Unlock()
		return invoker(ctx, method, req, reply, cc, opts...)
	}

	secondInterceptor := func(
		ctx context.Context,
		method string,
		req, reply any,
		cc *grpc.ClientConn,
		invoker grpc.UnaryInvoker,
		opts ...grpc.CallOption,
	) error {
		mu.Lock()
		secondCalled = true
		secondMethod = method
		mu.Unlock()
		return invoker(ctx, method, req, reply, cc, opts...)
	}

	client, err := NewClientWithOptions(&ClientParams{
		GRPCUnaryInterceptors: []grpc.UnaryClientInterceptor{firstInterceptor, secondInterceptor},
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(client).NotTo(gomega.BeNil())
	defer client.Close()

	_, err = client.Functions.FromName(t.Context(), "libmodal-test-support", "non-existent", nil)
	g.Expect(err).Should(gomega.HaveOccurred()) // don't care about success here, just need the RPC

	mu.Lock()
	g.Expect(firstCalled).To(gomega.BeTrue())
	g.Expect(firstMethod).To(gomega.ContainSubstring("ModalClient/"))
	g.Expect(secondCalled).To(gomega.BeTrue())
	g.Expect(secondMethod).To(gomega.ContainSubstring("ModalClient/"))
	mu.Unlock()
}

func TestHeaderInjectorUnaryInterceptor(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	c := &Client{
		profile:    Profile{TokenID: "test-token-id", TokenSecret: "test-token-secret"},
		sdkVersion: "1.2.3",
	}
	interceptor := headerInjectorUnaryInterceptor(c, "api.modal.com")

	var md metadata.MD
	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		md, _ = metadata.FromOutgoingContext(ctx)
		return nil
	}

	err := interceptor(t.Context(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(md.Get("x-modal-host")).To(gomega.Equal([]string{"api.modal.com"}))
	g.Expect(md.Get("x-modal-token-id")).To(gomega.Equal([]string{"test-token-id"}))
	g.Expect(md.Get("x-modal-libmodal-version")).To(gomega.Equal([]string{"modal-go/1.2.3"}))
}

func TestHeaderInjectorSendsAccessToken(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	c := &Client{
		profile:    Profile{AccessToken: "federated-token"},
		sdkVersion: "1.2.3",
	}
	interceptor := headerInjectorUnaryInterceptor(c, "api.modal.com")

	var md metadata.MD
	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		md, _ = metadata.FromOutgoingContext(ctx)
		return nil
	}

	err := interceptor(t.Context(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(md.Get("x-modal-access-token")).To(gomega.Equal([]string{"federated-token"}))
	g.Expect(md.Get("x-modal-token-id")).To(gomega.BeEmpty())
	g.Expect(md.Get("x-modal-token-secret")).To(gomega.BeEmpty())
	g.Expect(md.Get("x-modal-refresh-token")).To(gomega.BeEmpty())
}

// makeThrottleError builds a gRPC RESOURCE_EXHAUSTED error carrying an RPCRetryPolicy detail
// using the type.modal.com/ type URL prefix (matching the server-side encoding).
func makeThrottleError(t *testing.T, delaySecs float32) error {
	t.Helper()
	policy := pb.RPCRetryPolicy_builder{RetryAfterSecs: delaySecs}.Build()
	st := status.New(codes.ResourceExhausted, "server throttled")
	withDetails, err := statusWithDetails(st, policy)
	if err != nil {
		t.Fatalf("statusWithDetails: %v", err)
	}
	return withDetails.Err()
}

// statusWithDetails is like status.Status.WithDetails but uses type.modal.com/
// as the type URL prefix instead of the default type.googleapis.com/.
func statusWithDetails(s *status.Status, details ...proto.Message) (*status.Status, error) {
	if s.Code() == codes.OK {
		return nil, fmt.Errorf("no error details for status with code OK")
	}
	p := s.Proto()
	for _, detail := range details {
		b, err := proto.Marshal(detail)
		if err != nil {
			return nil, fmt.Errorf("proto.Marshal: %w", err)
		}
		fullName := string(detail.ProtoReflect().Descriptor().FullName())
		p.Details = append(p.Details, &anypb.Any{
			TypeUrl: "type.modal.com/" + fullName,
			Value:   b,
		})
	}
	return status.FromProto(p), nil
}

func TestClientSendsEachHeaderOnce(t *testing.T) {
	g := gomega.NewWithT(t)

	// The fake server answers AuthTokenGet with a token and fails every other request, recording
	// the metadata of each request it receives.
	var mu sync.Mutex
	received := map[string]metadata.MD{}
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	g.Expect(err).ToNot(gomega.HaveOccurred())
	srv := grpc.NewServer(grpc.UnknownServiceHandler(func(_ any, stream grpc.ServerStream) error {
		method, _ := grpc.MethodFromServerStream(stream)
		md, _ := metadata.FromIncomingContext(stream.Context())
		mu.Lock()
		received[method] = md
		mu.Unlock()
		if method == "/modal.client.ModalClient/AuthTokenGet" {
			return stream.SendMsg(pb.AuthTokenGetResponse_builder{Token: mockJWT(time.Now().Add(time.Hour).Unix())}.Build())
		}
		return status.Error(codes.PermissionDenied, "fake server")
	}))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)

	t.Setenv("MODAL_SERVER_URL", "http://"+lis.Addr().String())
	c, err := NewClientWithOptions(&ClientParams{TokenID: "ak-test", TokenSecret: "as-test", Logger: slog.New(slog.DiscardHandler)})
	g.Expect(err).ToNot(gomega.HaveOccurred())
	t.Cleanup(c.Close)

	// The first request fetches an auth token from inside the request's own interceptor chain.
	_, err = c.Secrets.FromName(context.Background(), "my-secret", nil)
	g.Expect(status.Code(err)).To(gomega.Equal(codes.PermissionDenied))

	mu.Lock()
	defer mu.Unlock()
	g.Expect(received).To(gomega.HaveLen(2))
	for method, md := range received {
		g.Expect(md.Get("x-modal-host")).ToNot(gomega.BeEmpty(), method)
		for key, values := range md {
			g.Expect(values).To(gomega.HaveLen(1), "%s: header %s", method, key)
		}
	}
}

func TestGetServerRetryPolicy(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	// Non-gRPC error returns nil.
	g.Expect(getServerRetryPolicy(errors.New("plain error"))).To(gomega.BeNil())

	// gRPC error without details returns nil.
	g.Expect(getServerRetryPolicy(status.Error(codes.Unavailable, "down"))).To(gomega.BeNil())

	// gRPC error with RPCRetryPolicy returns the policy.
	throttleErr := makeThrottleError(t, 2.5)
	result := getServerRetryPolicy(throttleErr)
	g.Expect(result).NotTo(gomega.BeNil())
	g.Expect(result.GetRetryAfterSecs()).To(gomega.BeNumerically("~", 2.5, 0.01))
}

func TestRetryInterceptorServerDrivenRetry(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 0.01)

	callCount := 0
	var lastMD metadata.MD
	c := &Client{logger: slog.New(slog.DiscardHandler)}
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		lastMD, _ = metadata.FromOutgoingContext(ctx)
		if callCount <= 3 {
			return throttleErr
		}
		return nil
	}

	err := interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(4)) // 3 throttle failures + 1 success

	// Server-driven retries tracked separately; client attempt counter stays at 0.
	g.Expect(lastMD.Get("x-throttle-retry-attempt")).To(gomega.Equal([]string{"3"}))
	g.Expect(lastMD.Get("x-retry-attempt")).To(gomega.Equal([]string{"0"}))
	g.Expect(lastMD.Get("x-throttle-retry-delay")).NotTo(gomega.BeEmpty())
	g.Expect(lastMD.Get("x-retry-delay")).To(gomega.BeEmpty()) // only sent when attempt > 0
}

func TestRetryInterceptorServerDrivenRetryDoesNotCountAgainstClientLimit(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 0.01)
	unavailableErr := status.Error(codes.Unavailable, "unavailable")

	callCount := 0
	c := &Client{logger: slog.New(slog.DiscardHandler)}
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		if callCount == 1 {
			return throttleErr
		}
		return unavailableErr
	}

	err := interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).Should(gomega.HaveOccurred())
	// 1 throttle retry + (defaultRetryAttempts+1) client attempts (attempts 0 through defaultRetryAttempts).
	g.Expect(callCount).To(gomega.Equal(1 + defaultRetryAttempts + 1))
}

func TestRetryInterceptorServerDrivenRetryContextCancelled(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 60.0) // long delay so the cancel fires first

	ctx, cancel := context.WithCancel(context.Background())
	callCount := 0
	c := &Client{logger: slog.New(slog.DiscardHandler)}
	interceptor := retryInterceptor(c)

	invoker := func(_ context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		cancel()
		return throttleErr
	}

	err := interceptor(ctx, "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(1)) // sleep cancelled immediately, no second attempt
}

func TestRetryInterceptorMaxThrottleWaitDisabled(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 0.01)

	callCount := 0
	zero := time.Duration(0)
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler), MaxThrottleWait: &zero})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		return throttleErr
	}

	err = interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	// Server-driven retries are disabled; the throttle error is returned immediately.
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(1))
}

func TestRetryInterceptorMaxThrottleWaitExceeded(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	// Server asks for a 60-second delay; cap is 10 seconds → should stop immediately.
	throttleErr := makeThrottleError(t, 60.0)

	callCount := 0
	cap := 10 * time.Second
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler), MaxThrottleWait: &cap})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		return throttleErr
	}

	err = interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).Should(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(1)) // stopped before sleeping
}

func TestRetryInterceptorMaxThrottleWaitNotExceeded(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	// Server asks for a 0.01-second delay; cap is 10 seconds → retries should proceed normally.
	throttleErr := makeThrottleError(t, 0.01)

	callCount := 0
	cap := 10 * time.Second
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler), MaxThrottleWait: &cap})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		if callCount <= 2 {
			return throttleErr
		}
		return nil
	}

	err = interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(3)) // 2 throttle failures + 1 success
}

func TestRetryInterceptorMaxThrottleWaitNil(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	// nil means no cap: retries should proceed normally regardless of server delay.
	throttleErr := makeThrottleError(t, 0.01)

	callCount := 0
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler), MaxThrottleWait: nil})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		if callCount <= 2 {
			return throttleErr
		}
		return nil
	}

	err = interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(callCount).To(gomega.Equal(3)) // 2 throttle failures + 1 success
}

func TestRetryInterceptorThrottleExceedingContextDeadline(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 60.0)

	callCount := 0
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler)})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		return throttleErr
	}

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	started := time.Now()
	err = interceptor(ctx, "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).To(gomega.MatchError(throttleErr))
	g.Expect(callCount).To(gomega.Equal(1))
	g.Expect(time.Since(started)).To(gomega.BeNumerically("<", 40*time.Millisecond))
}

func TestRetryInterceptorMaxThrottleWaitConfigHigherPrecedence(t *testing.T) {
	t.Setenv("MODAL_MAX_THROTTLE_WAIT", "30")
	g := gomega.NewWithT(t)

	cap := 10 * time.Second
	c, err := NewClientWithOptions(&ClientParams{Logger: slog.New(slog.DiscardHandler), MaxThrottleWait: &cap})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(*c.profile.MaxThrottleWait).Should(gomega.Equal(cap))
}

func TestRetryInterceptorServerDrivenRetryLogsWarning(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	throttleErr := makeThrottleError(t, 0.01)

	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelWarn}))

	callCount := 0
	c := &Client{logger: logger}
	interceptor := retryInterceptor(c)

	invoker := func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, opts ...grpc.CallOption) error {
		callCount++
		if callCount <= 2 {
			return throttleErr
		}
		return nil
	}

	err := interceptor(context.Background(), "/modal.client.ModalClient/AppGetOrCreate", nil, nil, nil, invoker)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(buf.String()).To(gomega.ContainSubstring("Server requested retry delay"))
}

// fakeServer records the requests a server started by startFakeServer receives.
type fakeServer struct {
	hits atomic.Int32
	// hosts holds the x-modal-host values of the most recent request.
	hosts atomic.Value
}

// startFakeServer serves gRPC on a local port and records the requests it receives. Every request
// fails with PermissionDenied, which the client does not retry.
func startFakeServer(t *testing.T) (string, *fakeServer) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	gomega.NewWithT(t).Expect(err).ToNot(gomega.HaveOccurred())
	fake := &fakeServer{}
	srv := grpc.NewServer(grpc.UnknownServiceHandler(func(_ any, stream grpc.ServerStream) error {
		fake.hits.Add(1)
		md, _ := metadata.FromIncomingContext(stream.Context())
		fake.hosts.Store(md.Get("x-modal-host"))
		return status.Error(codes.PermissionDenied, "fake server")
	}))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(srv.Stop)
	return "http://" + lis.Addr().String(), fake
}

// closedPortURL returns a URL on a local port with no listener, so connections are refused.
func closedPortURL(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	gomega.NewWithT(t).Expect(err).ToNot(gomega.HaveOccurred())
	addr := lis.Addr().String()
	gomega.NewWithT(t).Expect(lis.Close()).To(gomega.Succeed())
	return "http://" + addr
}

// blackholeURL returns a URL on a local port that accepts TCP connections but never responds.
func blackholeURL(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	gomega.NewWithT(t).Expect(err).ToNot(gomega.HaveOccurred())
	t.Cleanup(func() { _ = lis.Close() })
	go func() {
		for {
			conn, err := lis.Accept()
			if err != nil {
				return
			}
			t.Cleanup(func() { _ = conn.Close() })
		}
	}()
	return "http://" + lis.Addr().String()
}

// newClientForServerURL creates a client for serverURL and makes one request through it, so the
// caller can check which fake server received the request.
func newClientForServerURL(t *testing.T, serverURL string) {
	t.Helper()
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SERVER_URL", serverURL)
	c, err := NewClientWithOptions(&ClientParams{TokenID: "ak-test", TokenSecret: "as-test", Logger: slog.New(slog.DiscardHandler)})
	g.Expect(err).ToNot(gomega.HaveOccurred())
	t.Cleanup(c.Close)
	_, err = c.Secrets.FromName(context.Background(), "my-secret", nil)
	g.Expect(status.Code(errors.Unwrap(err))).To(gomega.Equal(codes.PermissionDenied))
}

func TestServerURLFallbackWhenPrimaryUnreachable(t *testing.T) {
	for name, primary := range map[string]func(*testing.T) string{
		"connection refused": closedPortURL,
		"dns failure":        func(*testing.T) string { return "http://modal-test-host.invalid:443" },
		"tls to plaintext": func(t *testing.T) string {
			url, _ := startFakeServer(t)
			return "https://" + url[len("http://"):]
		},
		"blackholed": blackholeURL,
	} {
		t.Run(name, func(t *testing.T) {
			g := gomega.NewWithT(t)
			secondary, fake := startFakeServer(t)
			newClientForServerURL(t, primary(t)+","+secondary)
			g.Expect(fake.hits.Load()).To(gomega.BeNumerically(">", 0))
		})
	}
}

func TestServerURLFallbackFailsOverWithoutStaggerOnFastFailure(t *testing.T) {
	g := gomega.NewWithT(t)
	secondary, fake := startFakeServer(t)
	start := time.Now()
	newClientForServerURL(t, closedPortURL(t)+","+secondary)
	g.Expect(time.Since(start)).To(gomega.BeNumerically("<", fallbackStaggerDelay))
	g.Expect(fake.hits.Load()).To(gomega.BeNumerically(">", 0))
}

func TestServerURLFallbackWaitsOutStaggerOnSilentPrimary(t *testing.T) {
	g := gomega.NewWithT(t)
	secondary, fake := startFakeServer(t)
	start := time.Now()
	newClientForServerURL(t, blackholeURL(t)+","+secondary)
	g.Expect(time.Since(start)).To(gomega.BeNumerically(">=", fallbackStaggerDelay))
	g.Expect(fake.hits.Load()).To(gomega.BeNumerically(">", 0))
}

func TestServerURLFallbackPrefersPrimaryWhenReachable(t *testing.T) {
	g := gomega.NewWithT(t)
	primary, primaryFake := startFakeServer(t)
	secondary, secondaryFake := startFakeServer(t)
	// Whitespace around the separator is ignored.
	newClientForServerURL(t, primary+" , "+secondary)
	g.Expect(primaryFake.hits.Load()).To(gomega.BeNumerically(">", 0))
	g.Expect(secondaryFake.hits.Load()).To(gomega.BeZero())
}

// localhostURL returns url, a URL on 127.0.0.1, with its host spelled "localhost". It reaches the
// same server under a different host name. Tests only use it for a secondary URL: localhost may
// resolve to ::1 first, and that failed attempt must not let a secondary race a reachable primary.
func localhostURL(url string) string {
	return strings.Replace(url, "127.0.0.1", "localhost", 1)
}

func TestServerURLFallbackSendsPrimaryHostWhenPrimaryReachable(t *testing.T) {
	g := gomega.NewWithT(t)
	primary, primaryFake := startFakeServer(t)
	secondary, _ := startFakeServer(t)
	newClientForServerURL(t, primary+","+localhostURL(secondary))
	g.Expect(primaryFake.hosts.Load()).To(gomega.HaveEach("127.0.0.1"))
}

func TestServerURLFallbackSendsSecondaryHostWhenPrimaryUnreachable(t *testing.T) {
	g := gomega.NewWithT(t)
	secondary, secondaryFake := startFakeServer(t)
	newClientForServerURL(t, closedPortURL(t)+","+localhostURL(secondary))
	g.Expect(secondaryFake.hosts.Load()).To(gomega.HaveEach("localhost"))
}

func TestServerURLFallbackUsesThirdURLWhenFirstTwoFail(t *testing.T) {
	g := gomega.NewWithT(t)
	third, fake := startFakeServer(t)
	newClientForServerURL(t, closedPortURL(t)+","+closedPortURL(t)+","+third)
	g.Expect(fake.hits.Load()).To(gomega.BeNumerically(">", 0))
}

func TestSingleServerURLConnectsLazily(t *testing.T) {
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_SERVER_URL", closedPortURL(t))
	start := time.Now()
	c, err := NewClientWithOptions(&ClientParams{TokenID: "ak-test", TokenSecret: "as-test", Logger: slog.New(slog.DiscardHandler)})
	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer c.Close()
	g.Expect(time.Since(start)).To(gomega.BeNumerically("<", time.Second))
}

func TestServerURLFallbackErrorsWhenAllURLsUnreachable(t *testing.T) {
	g := gomega.NewWithT(t)
	// NewClientWithOptions takes no context, so call the dialer directly to bound the wait.
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c := &Client{logger: slog.New(slog.DiscardHandler)}
	serverURL := closedPortURL(t) + "," + closedPortURL(t)
	conn, _, err := dialWithFallbacks(ctx, Profile{ServerURL: serverURL}, c)
	g.Expect(conn).To(gomega.BeNil())
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring(serverURL)))
}
