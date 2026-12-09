package modal

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/emptypb"
)

var credentialHeaders = []string{
	"x-modal-access-token",
	"x-modal-token-id",
	"x-modal-token-secret",
	"x-modal-refresh-token",
	"x-modal-auth-token",
}

type exchange struct {
	trustID       string
	identityToken string
	headers       metadata.MD
}

type fakeOIDCServer struct {
	pb.UnimplementedModalClientServer

	mu        sync.Mutex
	exchanges []exchange
	// Issued in order, one per exchange. The last one repeats.
	accessTokens       []string
	reject             error
	clientHelloHeaders metadata.MD
	authToken          string
	authTokenHeaders   metadata.MD
}

func (s *fakeOIDCServer) OIDCTokenExchange(ctx context.Context, req *pb.OIDCTokenExchangeRequest) (*pb.OIDCTokenExchangeResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	md, _ := metadata.FromIncomingContext(ctx)
	s.exchanges = append(s.exchanges, exchange{
		trustID:       req.GetOidcTrustId(),
		identityToken: req.GetIdentityToken(),
		headers:       md,
	})
	if s.reject != nil {
		return nil, s.reject
	}
	token := s.accessTokens[min(len(s.exchanges), len(s.accessTokens))-1]
	return pb.OIDCTokenExchangeResponse_builder{AccessToken: token}.Build(), nil
}

func (s *fakeOIDCServer) AuthTokenGet(ctx context.Context, _ *pb.AuthTokenGetRequest) (*pb.AuthTokenGetResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.authTokenHeaders, _ = metadata.FromIncomingContext(ctx)
	return pb.AuthTokenGetResponse_builder{Token: s.authToken}.Build(), nil
}

func (s *fakeOIDCServer) ClientHello(ctx context.Context, _ *emptypb.Empty) (*pb.ClientHelloResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.clientHelloHeaders, _ = metadata.FromIncomingContext(ctx)
	return &pb.ClientHelloResponse{}, nil
}

func (s *fakeOIDCServer) setReject(err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.reject = err
}

func (s *fakeOIDCServer) exchangeCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.exchanges)
}

func (s *fakeOIDCServer) exchangeAt(i int) exchange {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.exchanges[i]
}

func (s *fakeOIDCServer) helloHeader(key string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if values := s.clientHelloHeaders.Get(key); len(values) > 0 {
		return values[0]
	}
	return ""
}

func (s *fakeOIDCServer) authTokenHeader(key string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if values := s.authTokenHeaders.Get(key); len(values) > 0 {
		return values[0]
	}
	return ""
}

// expiredToken is renewed by the next request.
func expiredToken(n int) string {
	return mockJWT(time.Now().Unix() - int64(n))
}

func startFakeOIDCServer(t *testing.T, fake *fakeOIDCServer) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	gomega.NewWithT(t).Expect(err).ToNot(gomega.HaveOccurred())
	server := grpc.NewServer()
	pb.RegisterModalClientServer(server, fake)
	go func() { _ = server.Serve(lis) }()
	t.Cleanup(server.Stop)
	return "http://" + lis.Addr().String()
}

// oidcTestEnv clears every credential setting.
func oidcTestEnv(t *testing.T) {
	t.Helper()
	for _, name := range []string{
		"MODAL_SERVER_URL", "MODAL_PROFILE", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ACCESS_TOKEN",
		"MODAL_OAUTH_REFRESH_TOKEN", "MODAL_OAUTH_CLIENT_ID", "MODAL_OAUTH_JWT_KEY",
		"MODAL_OIDC_TOKEN_FILE", "MODAL_OIDC_TRUST_ID",
	} {
		t.Setenv(name, "")
	}
}

func writeIdentityToken(t *testing.T, contents string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "token")
	gomega.NewWithT(t).Expect(os.WriteFile(path, []byte(contents), 0o600)).To(gomega.Succeed())
	return path
}

func dialOIDCClient(t *testing.T, serverURL, tokenFile string, params *ClientParams) *Client {
	t.Helper()
	if params == nil {
		params = &ClientParams{}
	}
	params.Config = &config{"oidc": {
		Active:        true,
		ServerURL:     serverURL,
		OIDCTokenFile: tokenFile,
		OIDCTrustID:   "ot-trust",
	}}
	client, err := NewClientWithOptions(params)
	gomega.NewWithT(t).Expect(err).ToNot(gomega.HaveOccurred())
	t.Cleanup(client.Close)
	return client
}

func newOIDCClient(t *testing.T, serverURL, tokenFile string, params *ClientParams) *Client {
	t.Helper()
	client := dialOIDCClient(t, serverURL, tokenFile, params)
	// Keeps AuthTokenGet out of these tests.
	exp := time.Now().Unix() + 3600
	client.authTokenManager.SetToken(mockJWT(exp), exp)
	return client
}

func hello(c *Client) error {
	_, err := c.cpClient.ClientHello(context.Background(), &emptypb.Empty{})
	return err
}

func TestOIDCRequestsCarryTheExchangedAccessToken(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{accessTokens: []string{mockJWT(time.Now().Unix() + 3600)}}
	url := startFakeOIDCServer(t, fake)
	client := newOIDCClient(t, url, writeIdentityToken(t, "identity-jwt\n"), nil)

	g.Expect(hello(client)).To(gomega.Succeed())

	g.Expect(fake.helloHeader("x-modal-access-token")).To(gomega.Equal(fake.accessTokens[0]))
	g.Expect(fake.exchangeCount()).To(gomega.Equal(1))
	first := fake.exchangeAt(0)
	g.Expect(first.trustID).To(gomega.Equal("ot-trust"))
	g.Expect(first.identityToken).To(gomega.Equal("identity-jwt"))
}

func TestOIDCFirstRequestAlsoFetchesTheAuthToken(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	accessToken := mockJWT(time.Now().Unix() + 3600)
	fake := &fakeOIDCServer{accessTokens: []string{accessToken}, authToken: mockJWT(time.Now().Unix() + 3600)}
	url := startFakeOIDCServer(t, fake)
	client := dialOIDCClient(t, url, writeIdentityToken(t, "identity-jwt"), nil)

	g.Expect(hello(client)).To(gomega.Succeed())

	g.Expect(fake.authTokenHeader("x-modal-access-token")).To(gomega.Equal(accessToken))
	g.Expect(fake.helloHeader("x-modal-access-token")).To(gomega.Equal(accessToken))
	g.Expect(fake.helloHeader("x-modal-auth-token")).To(gomega.Equal(fake.authToken))
	g.Expect(fake.exchangeCount()).To(gomega.Equal(1))
}

func TestOIDCExchangeCarriesNoModalCredentials(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{accessTokens: []string{mockJWT(time.Now().Unix() + 3600)}}
	url := startFakeOIDCServer(t, fake)
	client := newOIDCClient(t, url, writeIdentityToken(t, "identity-jwt"), nil)

	g.Expect(hello(client)).To(gomega.Succeed())

	headers := fake.exchangeAt(0).headers
	for _, name := range credentialHeaders {
		g.Expect(headers.Get(name)).To(gomega.BeEmpty(), name)
	}
	g.Expect(headers.Get("x-modal-client-type")).ToNot(gomega.BeEmpty())
}

func TestOIDCExchangeIsHiddenFromCustomInterceptors(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{accessTokens: []string{mockJWT(time.Now().Unix() + 3600)}}
	url := startFakeOIDCServer(t, fake)
	var mu sync.Mutex
	var methods []string
	client := newOIDCClient(t, url, writeIdentityToken(t, "identity-jwt"), &ClientParams{
		GRPCUnaryInterceptors: []grpc.UnaryClientInterceptor{
			func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, invoker grpc.UnaryInvoker, opts ...grpc.CallOption) error {
				mu.Lock()
				methods = append(methods, method)
				mu.Unlock()
				return invoker(ctx, method, req, reply, cc, opts...)
			},
		},
	})

	g.Expect(hello(client)).To(gomega.Succeed())

	mu.Lock()
	defer mu.Unlock()
	g.Expect(methods).To(gomega.ContainElement("/modal.client.ModalClient/ClientHello"))
	g.Expect(methods).ToNot(gomega.ContainElement("/modal.client.ModalClient/OIDCTokenExchange"))
}

func TestOIDCRenewalReadsTheIdentityTokenFileAgain(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{accessTokens: []string{expiredToken(10), expiredToken(20)}}
	url := startFakeOIDCServer(t, fake)
	path := writeIdentityToken(t, "identity-1")
	client := newOIDCClient(t, url, path, nil)

	g.Expect(hello(client)).To(gomega.Succeed())
	g.Expect(os.WriteFile(path, []byte("identity-2"), 0o600)).To(gomega.Succeed())
	g.Expect(hello(client)).To(gomega.Succeed())

	g.Expect(fake.exchangeCount()).To(gomega.Equal(2))
	g.Expect(fake.exchangeAt(0).identityToken).To(gomega.Equal("identity-1"))
	g.Expect(fake.exchangeAt(1).identityToken).To(gomega.Equal("identity-2"))
	g.Expect(fake.helloHeader("x-modal-access-token")).To(gomega.Equal(fake.accessTokens[1]))
}

func TestOIDCRejectedRenewalKeepsTheCachedAccessToken(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{accessTokens: []string{expiredToken(10)}}
	url := startFakeOIDCServer(t, fake)
	client := newOIDCClient(t, url, writeIdentityToken(t, "identity-jwt"), nil)
	g.Expect(hello(client)).To(gomega.Succeed())

	fake.setReject(status.Error(codes.Unauthenticated, "The identity token was not accepted for this OIDC trust."))

	g.Expect(hello(client)).To(gomega.Succeed())
	g.Expect(fake.exchangeCount()).To(gomega.Equal(2))
	g.Expect(fake.helloHeader("x-modal-access-token")).To(gomega.Equal(fake.accessTokens[0]))
}

func TestOIDCRejectedIdentityTokenFailsWithoutACachedAccessToken(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{}
	fake.setReject(status.Error(codes.PermissionDenied, "The identity token was not accepted for this OIDC trust."))
	url := startFakeOIDCServer(t, fake)
	client := newOIDCClient(t, url, writeIdentityToken(t, "identity-jwt"), nil)

	err := hello(client)

	g.Expect(status.Code(err)).To(gomega.Equal(codes.Unauthenticated))
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("The identity token was not accepted for this OIDC trust.")))
	g.Expect(fake.exchangeCount()).To(gomega.Equal(1))
}

func TestOIDCUnreadableIdentityTokenFileIsAnInvalidError(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	fake := &fakeOIDCServer{}
	url := startFakeOIDCServer(t, fake)

	missing := newOIDCClient(t, url, filepath.Join(t.TempDir(), "missing"), nil)
	var invalid InvalidError
	err := hello(missing)
	g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("Could not read the OIDC token file")))

	empty := newOIDCClient(t, url, writeIdentityToken(t, " \n"), nil)
	err = hello(empty)
	g.Expect(errors.As(err, &invalid)).To(gomega.BeTrue())
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("is empty")))

	g.Expect(fake.exchangeCount()).To(gomega.Equal(0))
}

func TestOIDCTokenFileExpandsTheHomeDirectory(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	g.Expect(os.WriteFile(filepath.Join(home, "identity"), []byte("home-identity"), 0o600)).To(gomega.Succeed())
	fake := &fakeOIDCServer{accessTokens: []string{mockJWT(time.Now().Unix() + 3600)}}
	url := startFakeOIDCServer(t, fake)
	client := newOIDCClient(t, url, "~/identity", nil)

	g.Expect(hello(client)).To(gomega.Succeed())

	g.Expect(fake.exchangeAt(0).identityToken).To(gomega.Equal("home-identity"))
}

func TestOIDCSettingsComeFromTheEnvironment(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	t.Setenv("MODAL_OIDC_TOKEN_FILE", "/run/identity")
	t.Setenv("MODAL_OIDC_TRUST_ID", "ot-env")

	profile := getProfile("", config{})

	g.Expect(profile.OIDCTokenFile).To(gomega.Equal("/run/identity"))
	g.Expect(profile.OIDCTrustID).To(gomega.Equal("ot-env"))
	g.Expect(validateProfileCredentials(profile, false)).To(gomega.Succeed())
}

func TestOIDCSettingsComeFromTheConfigFile(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "modal.toml")
	toml := "[oidc]\nactive = true\noidc_token_file = \"/run/identity\"\noidc_trust_id = \"ot-file\"\n"
	g.Expect(os.WriteFile(path, []byte(toml), 0o600)).To(gomega.Succeed())
	t.Setenv("MODAL_CONFIG_PATH", path)

	cfg, err := readConfigFile()
	g.Expect(err).ToNot(gomega.HaveOccurred())
	profile := getProfile("", cfg)

	g.Expect(profile.OIDCTokenFile).To(gomega.Equal("/run/identity"))
	g.Expect(profile.OIDCTrustID).To(gomega.Equal("ot-file"))
}

func TestOIDCSettingsMustBeConfiguredTogether(t *testing.T) {
	g := gomega.NewWithT(t)

	err := validateProfileCredentials(Profile{OIDCTokenFile: "/run/identity"}, false)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("OIDC token file and trust ID must both be configured")))

	err = validateProfileCredentials(Profile{OIDCTrustID: "ot-trust"}, false)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("OIDC token file and trust ID must both be configured")))
}

func TestOIDCCannotBeCombinedWithOtherCredentials(t *testing.T) {
	g := gomega.NewWithT(t)
	oidc := Profile{OIDCTokenFile: "/run/identity", OIDCTrustID: "ot-trust"}

	withToken := oidc
	withToken.TokenID, withToken.TokenSecret = "ak-id", "as-secret"
	g.Expect(validateProfileCredentials(withToken, false)).To(
		gomega.MatchError(gomega.ContainSubstring("can't be combined: Modal token, OIDC")))

	withAccessToken := oidc
	withAccessToken.AccessToken = "access-token"
	g.Expect(validateProfileCredentials(withAccessToken, false)).To(
		gomega.MatchError(gomega.ContainSubstring("can't be combined: access token, OIDC")))

	g.Expect(validateProfileCredentials(oidc, true)).To(
		gomega.MatchError(gomega.ContainSubstring("can't be combined: OIDC, OAuth")))
}

type oidcStubClient struct {
	pb.ModalClientClient
}

func TestExplicitCredentialsReplaceOIDCProfileSettings(t *testing.T) {
	oidcTestEnv(t)
	g := gomega.NewWithT(t)
	cfg := &config{"oidc": {Active: true, OIDCTokenFile: "/run/identity", OIDCTrustID: "ot-trust"}}

	client, err := NewClientWithOptions(&ClientParams{
		Config:             cfg,
		AccessToken:        "access-token",
		ControlPlaneClient: oidcStubClient{},
	})

	g.Expect(err).ToNot(gomega.HaveOccurred())
	defer client.Close()
	g.Expect(client.profile.OIDCTokenFile).To(gomega.BeEmpty())
	g.Expect(client.profile.OIDCTrustID).To(gomega.BeEmpty())
	g.Expect(client.oidcTokenManager).To(gomega.BeNil())
}
