package modal

// oidc.go exchanges an OIDC identity token from a file for a Modal access token.

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
)

// identityTokenRejectedError carries no gRPC status, so authTokenManager keeps using a cached access token
// instead of failing fast. oidcAuthError turns it into Unauthenticated when there is no cached token.
type identityTokenRejectedError struct {
	message string
}

func (e *identityTokenRejectedError) Error() string {
	return e.message
}

func oidcAuthError(err error) error {
	var rejected *identityTokenRejectedError
	if errors.As(err, &rejected) {
		return status.Error(codes.Unauthenticated, rejected.message)
	}
	return err
}

func readIdentityToken(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		var pathErr *os.PathError
		if errors.As(err, &pathErr) {
			err = pathErr.Err
		}
		return "", InvalidError{Exception: "Could not read the OIDC token file " + path + ": " + err.Error() + "."}
	}
	token := strings.TrimSpace(string(data))
	if token == "" {
		return "", InvalidError{Exception: "The OIDC token file " + path + " is empty."}
	}
	return token, nil
}

// expandUser replaces a leading "~" in path with the user's home directory.
func expandUser(path string) string {
	if path != "~" && !strings.HasPrefix(path, "~/") {
		return path
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return path
	}
	return filepath.Join(home, path[1:])
}

// oidcTokenFetcher exchanges the identity token in tokenFile for a Modal access token. The file is read
// again for every exchange, over a connection with no Modal credentials.
func oidcTokenFetcher(
	tokenFile, trustID string,
	connect func(ctx context.Context) (pb.ModalClientClient, func(), error),
) tokenFetcher {
	path := expandUser(tokenFile)
	return func(ctx context.Context, opts ...grpc.CallOption) (string, error) {
		identityToken, err := readIdentityToken(path)
		if err != nil {
			return "", err
		}
		client, closeConn, err := connect(ctx)
		if err != nil {
			return "", err
		}
		defer closeConn()
		resp, err := client.OIDCTokenExchange(ctx, pb.OIDCTokenExchangeRequest_builder{
			OidcTrustId:   trustID,
			IdentityToken: identityToken,
		}.Build(), opts...)
		if err != nil {
			if isAuthDenied(err) {
				return "", &identityTokenRejectedError{message: status.Convert(err).Message()}
			}
			return "", err
		}
		return resp.GetAccessToken(), nil
	}
}

// connectAnonymous connects without Modal credentials or custom interceptors, so those never see the identity token.
func (c *Client) connectAnonymous(ctx context.Context) (pb.ModalClientClient, func(), error) {
	anonymous := &Client{
		profile:             c.profile,
		sdkVersion:          c.sdkVersion,
		logger:              c.logger,
		serverWarningLogger: c.serverWarningLogger,
		anonymous:           true,
	}
	conn, client, err := dialWithFallbacks(ctx, anonymous.profile, anonymous)
	if err != nil {
		return nil, nil, err
	}
	return client, func() { _ = conn.Close() }, nil
}
