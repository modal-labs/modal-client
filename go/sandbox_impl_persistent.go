package modal

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// Default lifetime limits of each session of a persistent Sandbox. A session
// that hits one is paused.
const (
	persistentSandboxSessionTimeout     = 60 * time.Minute
	persistentSandboxSessionIdleTimeout = 5 * time.Minute
)

// The experimental options that set the session timeout and session idle
// timeout of a persistent Sandbox, in whole seconds.
const (
	sessionTimeoutOption     = "persistent_sandbox_session_timeout"
	sessionIdleTimeoutOption = "persistent_sandbox_session_idle_timeout"
)

// How long a session lets running commands finish before it stops, by
// default and at most.
const (
	persistentSandboxDrainTimeout    = time.Minute
	persistentSandboxMaxDrainTimeout = 10 * time.Minute
)

// The experimental option that sets a persistent Sandbox's drain timeout, in
// whole seconds.
const drainTimeoutSecsOption = "drain_timeout_secs"

// The experimental option that resumes a paused persistent Sandbox when a
// client connects to one of its encrypted ports.
const resumeOnConnectOption = "resume_on_connect"

// persistentDrainTimeout returns the drain timeout the "drain_timeout_secs"
// experimental option sets, or the default when it is unset.
func persistentDrainTimeout(options map[string]any) (time.Duration, error) {
	drainTimeout, err := persistentOptionDuration(options, drainTimeoutSecsOption, persistentSandboxDrainTimeout)
	if err != nil {
		return 0, err
	}
	if drainTimeout > persistentSandboxMaxDrainTimeout {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option "drain_timeout_secs" must be between 1 and %d, got %d.`, int(persistentSandboxMaxDrainTimeout/time.Second), int(drainTimeout/time.Second))}
	}
	return drainTimeout, nil
}

// persistentOptionDuration returns the duration the experimental option name
// sets, a positive whole number of seconds, or def when it is unset.
func persistentOptionDuration(options map[string]any, name string, def time.Duration) (time.Duration, error) {
	value, set := options[name]
	if !set {
		return def, nil
	}
	secs, ok := value.(int)
	if !ok {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option %q must be an int, got %T.`, name, value)}
	}
	if secs <= 0 {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option %q must be positive, got %d.`, name, secs)}
	}
	return time.Duration(secs) * time.Second, nil
}

// Resuming is unavailable while the previous session drains and saves its
// state, or another resume is in progress, so it is retried for the longest
// drain plus time to save the state.
const persistentResumeRetryTimeout = persistentSandboxMaxDrainTimeout + 10*time.Minute

// Pausing is unavailable while a session is starting, so it is retried this
// long.
const persistentPauseRetryTimeout = 120 * time.Second

// Busy retries back off between these delays.
const (
	persistentBusyRetryMinDelay = time.Second
	persistentBusyRetryMaxDelay = 10 * time.Second
)

// retryWhileBusy calls call until it succeeds, retrying retryable errors until
// deadline. Only for calls that are idempotent. It backs off on its own, so
// call should disable the client's per-call retries.
func retryWhileBusy[T any](ctx context.Context, deadline time.Time, call func() (T, error)) (T, error) {
	delay := persistentBusyRetryMinDelay
	for {
		resp, err := call()
		if err == nil || !isRetryableGrpc(err) || ctx.Err() != nil || time.Now().After(deadline) {
			return resp, err
		}
		select {
		case <-ctx.Done():
			var zero T
			return zero, ctx.Err()
		case <-time.After(delay):
		}
		delay = min(delay*2, persistentBusyRetryMaxDelay)
	}
}

// noCallRetries disables the client's per-call retries.
func noCallRetries() retryCallOption {
	retries := 0
	return retryCallOption{retries: &retries}
}

// How often wait checks whether the persistent Sandbox has been terminated.
const persistentWaitPollInterval = time.Second

var persistentTerminatedResult = pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_TERMINATED}.Build()

// isNonRecoverableError reports errors caused by the caller rather than by the
// session, which a new session can't fix.
func isNonRecoverableError(err error) bool {
	var invalid InvalidError
	var terminated SandboxTerminatedError
	var closed ClientClosedError
	return errors.As(err, &invalid) || errors.As(err, &terminated) || errors.As(err, &closed)
}

// hasShuttingDownMarker reports whether err carries TaskShuttingDown: the
// session was shutting down and never started the failed request.
func hasShuttingDownMarker(err error) bool {
	st, ok := status.FromError(err)
	if !ok {
		return false
	}
	for _, detail := range st.Details() {
		if _, ok := detail.(*pb.TaskShuttingDown); ok {
			return true
		}
	}
	return false
}

// sessionStopping reports whether the server said the session takes no new
// work.
func sessionStopping(err error) bool {
	if hasShuttingDownMarker(err) {
		return true
	}
	switch taskErrorDetail(err).GetTaskState() {
	case pb.TaskErrorDetail_TASK_STATE_DRAINING,
		pb.TaskErrorDetail_TASK_STATE_TEARING_DOWN,
		pb.TaskErrorDetail_TASK_STATE_FINISHED:
		return true
	}
	return false
}

func canReportPaused(err error) bool {
	return sessionStopping(err) || !isNonRecoverableError(err)
}

// sandboxImplPersistent backs a persistent Sandbox, whose object ID is the ID
// of the persistent Sandbox.
//
// Work that a new session can run resumes a stopped session, unless
// disableImplicitResume is set.
type sandboxImplPersistent struct {
	client *Client
	id     string // the persistent Sandbox ID
	// disableImplicitResume is set before the handle is shared and never changes.
	disableImplicitResume bool
	// implicitResumeMu lets concurrent operations share one implicit resume.
	implicitResumeMu sync.Mutex

	mu       sync.Mutex // protects metadata, session, closed
	metadata *pb.SxSandboxInfo
	// session is the current session, which this handle sends work to. It may
	// reject work at any time, since it can expire without this handle knowing.
	// After termination, it is the last session.
	session *sandboxImplV2
	// expired is set once this handle knows that the current session has
	// expired. Only a new current session clears it.
	expired         bool
	closed          bool
	sessionLookupMu sync.Mutex
}

func newSandboxImplPersistent(client *Client, id string, info *pb.SxSandboxInfo) *sandboxImplPersistent {
	p := &sandboxImplPersistent{client: client, id: id, disableImplicitResume: client.profile.SandboxExplicitResume}
	if info != nil {
		p.applyMetadata(info, nil, false)
	}
	return p
}

// sessionForWork returns the session to send work to, going by metadata that
// may be out of date. The returned session may still reject the work.
// Session-bound work addresses a task, process or sidecar container of the
// current session, so it never resumes.
func (p *sandboxImplPersistent) sessionForWork(ctx context.Context, sessionBound bool) (*sandboxImplV2, error) {
	if err := p.checkOpen(); err != nil {
		return nil, err
	}
	if _, err := p.ensureMetadata(ctx); err != nil {
		return nil, err
	}
	session, err := p.knownSession()
	var paused SandboxPaused
	if errors.As(err, &paused) && !sessionBound && !p.disableImplicitResume {
		return p.resumeImplicitly(ctx, p.currentSession())
	}
	return session, err
}

// resumeImplicitly returns a session that replaces stopped, resuming unless a
// concurrent operation already has.
func (p *sandboxImplPersistent) resumeImplicitly(ctx context.Context, stopped *sandboxImplV2) (*sandboxImplV2, error) {
	p.implicitResumeMu.Lock()
	defer p.implicitResumeMu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	session, err := p.knownSession()
	var paused SandboxPaused
	if err != nil && !errors.As(err, &paused) {
		return nil, err
	}
	if err == nil && session != stopped {
		return session, nil
	}
	if err := p.resume(ctx); err != nil {
		return nil, err
	}
	return p.knownSession()
}

// knownSession returns the current session without looking anything up.
func (p *sandboxImplPersistent) knownSession() (*sandboxImplV2, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	if p.metadata.HasTerminatedAt() {
		return nil, p.terminatedError()
	}
	if p.session == nil || p.expired {
		return nil, persistentSessionPaused()
	}
	return p.session, nil
}

// createSandboxPersistent creates a persistent Sandbox and returns the
// implementation for its first session.
func createSandboxPersistent(ctx context.Context, client *Client, app *App, image *Image, params *SandboxCreateParams) (sandboxImpl, error) {
	if params.Timeout != 0 || params.IdleTimeout != 0 {
		return nil, InvalidError{Exception: "Persistent Sandboxes manage their own session timeouts and don't support Timeout or IdleTimeout."}
	}
	if params.requestsGPU() || params.PTY {
		return nil, InvalidError{Exception: "GPUs and PTYs are not supported by persistent Sandboxes yet."}
	}
	if params.ExperimentalEnableSnapshot {
		return nil, InvalidError{Exception: "Memory snapshots are not supported by persistent Sandboxes."}
	}
	if len(params.Env) > 0 {
		return nil, InvalidError{Exception: "Env is not supported by persistent Sandboxes yet."}
	}
	if len(params.OutboundPolicy.ephemeralSecretRefs()) > 0 {
		return nil, InvalidError{Exception: "Ephemeral credentials are not supported by persistent Sandboxes yet."}
	}
	drainTimeout, err := persistentDrainTimeout(params.ExperimentalOptions)
	if err != nil {
		return nil, err
	}
	sessionTimeout, err := persistentOptionDuration(params.ExperimentalOptions, sessionTimeoutOption, persistentSandboxSessionTimeout)
	if err != nil {
		return nil, err
	}
	sessionIdleTimeout, err := persistentOptionDuration(params.ExperimentalOptions, sessionIdleTimeoutOption, persistentSandboxSessionIdleTimeout)
	if err != nil {
		return nil, err
	}

	image, err = image.Build(ctx, app, nil)
	if err != nil {
		return nil, err
	}

	resolvable := resolvableSecrets(params.Secrets)
	if err := hydrateSandboxSecrets(ctx, client, append(append(append([]*Secret{}, resolvable...), params.ExperimentalOutboundPolicy.secrets()...), params.OutboundPolicy.secrets()...), params.CloudBucketMounts); err != nil {
		return nil, err
	}
	// Every session is created from the same definition, so credentials must
	// live in server-side Secrets rather than inline in the request.
	sources, err := secretSources(params.Secrets, nil)
	if err != nil {
		return nil, err
	}
	for _, source := range sources {
		if source.HasEnv() {
			return nil, InvalidError{Exception: "Ephemeral credentials are not supported by persistent Sandboxes yet."}
		}
	}

	definitionParams := *params
	definitionParams.Secrets = resolvable
	definitionParams.Timeout = sessionTimeout
	definitionParams.IdleTimeout = sessionIdleTimeout
	definitionParams.drainTimeout = drainTimeout
	v2Req, err := buildSandboxCreateV2RequestProto(app.AppID, image.ImageID, definitionParams, sources)
	if err != nil {
		return nil, err
	}
	warnDeprecatedNetworkParams(ctx, client.logger, params)

	resp, err := client.cpClient.SxSandboxCreate(ctx, pb.SxSandboxCreateRequest_builder{
		AppId:      v2Req.GetAppId(),
		Definition: v2Req.GetDefinition(),
		Tags:       v2Req.GetTags(),
	}.Build())
	if err != nil {
		if status, ok := status.FromError(err); ok && status.Code() == codes.AlreadyExists {
			return nil, AlreadyExistsError{Exception: status.Message()}
		}
		return nil, err
	}
	client.logger.DebugContext(ctx, "Created persistent Sandbox",
		"persistent_sandbox_id", resp.GetSxId(),
		"sandbox_id", resp.GetSandboxId())
	impl := newSandboxImplPersistent(client, resp.GetSxId(), resp.GetSandbox())
	return impl, nil
}

func (p *sandboxImplPersistent) sandboxID() string    { return p.id }
func (p *sandboxImplPersistent) modalClient() *Client { return p.client }

// currentSession returns the session operations are currently forwarded to.
func (p *sandboxImplPersistent) currentSession() *sandboxImplV2 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.session
}

func (p *sandboxImplPersistent) isTerminated() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.metadata.HasTerminatedAt()
}

// Session lookup and resume

func persistentSessionPaused() SandboxPaused {
	return SandboxPaused{Exception: "The current Sandbox session has stopped or is shutting down. Call ExperimentalResume and retry."}
}

// maxResumesPerOperation is how many times one operation resumes a session
// that stopped while the operation was being sent.
const maxResumesPerOperation = 3

// run runs op on the session. Each time the session has stopped accepting
// work, it runs op on a resumed session. Another caller can pause a session
// that was just resumed, so the operation may resume more than once. With
// implicit resume disabled, or for session-bound work, a stopped session is
// reported instead.
func run[T any](
	ctx context.Context,
	p *sandboxImplPersistent,
	sessionBound bool,
	op func(session *sandboxImplV2) (T, error),
) (T, error) {
	var zero T
	session, err := p.sessionForWork(ctx, sessionBound)
	if err != nil {
		return zero, err
	}
	for resumesLeft := maxResumesPerOperation; ; resumesLeft-- {
		result, err := op(session)
		if err == nil || resumesLeft == 0 || !canReportPaused(err) {
			return result, err
		}
		session, err = p.sessionAfterError(ctx, session, err, sessionBound)
		if err != nil {
			return result, err
		}
	}
}

// sessionAfterError returns a resumed session to retry on if session has
// stopped. Otherwise it returns the error to report.
func (p *sandboxImplPersistent) sessionAfterError(ctx context.Context, session *sandboxImplV2, err error, sessionBound bool) (*sandboxImplV2, error) {
	err = p.sessionError(ctx, session, err)
	var paused SandboxPaused
	if !errors.As(err, &paused) || sessionBound || p.disableImplicitResume {
		return nil, err
	}
	return p.resumeImplicitly(ctx, session)
}

func (p *sandboxImplPersistent) sessionError(ctx context.Context, session *sandboxImplV2, err error) error {
	if ctx.Err() != nil {
		return err
	}
	p.mu.Lock()
	current := p.session == session && !p.metadata.HasTerminatedAt()
	if current && sessionStopping(err) {
		p.expired = true
	}
	p.mu.Unlock()
	if current {
		_ = p.refreshMetadata(ctx, session)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.metadata.HasTerminatedAt() {
		return p.terminatedError()
	}
	if p.session != session || p.expired {
		return persistentSessionPaused()
	}
	return err
}

func runErr(ctx context.Context, p *sandboxImplPersistent, sessionBound bool, op func(session *sandboxImplV2) error) error {
	_, err := run(ctx, p, sessionBound, func(session *sandboxImplV2) (struct{}, error) {
		return struct{}{}, op(session)
	})
	return err
}

// A status read may expire the session it observed. Only discovery, resume
// and authoritative termination metadata can choose a session.
func (p *sandboxImplPersistent) refreshMetadata(ctx context.Context, observed *sandboxImplV2) error {
	resp, err := p.client.cpClient.SxSandboxGet(ctx, pb.SxSandboxGetRequest_builder{SxId: p.id}.Build())
	if err == nil {
		p.applyMetadata(resp.GetSandbox(), observed, false)
	}
	return err
}

func (p *sandboxImplPersistent) applyMetadata(info *pb.SxSandboxInfo, observed *sandboxImplV2, resume bool) {
	p.mu.Lock()
	previous := p.session
	if p.metadata.HasTerminatedAt() || (!info.HasTerminatedAt() && !resume && observed != previous) {
		p.mu.Unlock()
		return
	}
	assign := p.metadata == nil || resume || info.HasTerminatedAt()
	p.metadata = info
	id := info.GetCurrentSandboxId()
	if previous != nil && (id != previous.id || info.GetCurrentSessionExpired() || info.HasTerminatedAt()) {
		p.expired = true
	}
	if !assign || (previous != nil && previous.id == id) {
		p.mu.Unlock()
		return
	}
	p.session = nil
	if id != "" {
		p.session = newSandboxImplV2(p.client, id, sandboxImplParams{})
	}
	p.expired = info.GetCurrentSessionExpired() || info.HasTerminatedAt()
	session, closed := p.session, p.closed
	p.mu.Unlock()
	if previous != nil {
		previous.close()
	}
	if closed && session != nil {
		session.close()
	}
}

func (p *sandboxImplPersistent) knownMetadata() *pb.SxSandboxInfo {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.metadata
}

func (p *sandboxImplPersistent) ensureMetadata(ctx context.Context) (*pb.SxSandboxInfo, error) {
	if info := p.knownMetadata(); info != nil {
		return info, nil
	}
	p.sessionLookupMu.Lock()
	defer p.sessionLookupMu.Unlock()
	if p.knownMetadata() == nil {
		if err := p.refreshMetadata(ctx, nil); err != nil {
			return nil, err
		}
	}
	return p.knownMetadata(), nil
}

func (p *sandboxImplPersistent) checkOpen() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	return nil
}

func (p *sandboxImplPersistent) terminatedError() error {
	return SandboxTerminatedError{Exception: fmt.Sprintf("Persistent Sandbox %s has been terminated.", p.id)}
}

func (p *sandboxImplPersistent) checkNotTerminated() error {
	if p.isTerminated() {
		return p.terminatedError()
	}
	return nil
}

// Operations

// Each session runs its own entrypoint, so the entrypoint's stdio streams
// can't follow one process across sessions. They fail when used.
var errPersistentStdioUnsupported = InvalidError{Exception: "Reading or writing the entrypoint's stdin, stdout or stderr isn't supported for persistent Sandboxes yet. Use Exec to run commands."}

func (p *sandboxImplPersistent) stdioUnsupported(context.Context) (string, *taskCommandRouterClient, error) {
	if err := p.checkOpen(); err != nil {
		return "", nil, err
	}
	return "", nil, errPersistentStdioUnsupported
}

func (p *sandboxImplPersistent) stdin() io.WriteCloser {
	return &sbStdinV2{getCommandRouter: p.stdioUnsupported}
}

func (p *sandboxImplPersistent) outputStream(fd pb.FileDescriptor) io.ReadCloser {
	return &lazyStreamReader{
		readCheck: p.checkOpen,
		initFunc: func() io.ReadCloser {
			return failedReader{err: errPersistentStdioUnsupported}
		},
	}
}

// getTags reads the tags the persistent Sandbox was created with. They never
// change, so reading them never resumes it.
func (p *sandboxImplPersistent) getTags(ctx context.Context) (map[string]string, error) {
	resp, err := p.client.cpClient.SxSandboxGet(ctx, pb.SxSandboxGetRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return nil, err
	}
	tags := make(map[string]string, len(resp.GetSandbox().GetTags()))
	for _, tag := range resp.GetSandbox().GetTags() {
		tags[tag.GetTagName()] = tag.GetTagValue()
	}
	return tags, nil
}

func (p *sandboxImplPersistent) setTags(ctx context.Context, tags map[string]string) error {
	return InvalidError{Exception: "The tags of a persistent Sandbox can't be changed; pass them to Sandboxes.Create instead."}
}

func (p *sandboxImplPersistent) setName(ctx context.Context, name string) error {
	return InvalidError{Exception: "The name of a persistent Sandbox can't be changed."}
}

// createConnectToken addresses the persistent Sandbox, not a session, so its
// tokens keep working across sessions and are created without resuming it.
func (p *sandboxImplPersistent) createConnectToken(ctx context.Context, port uint32, userMetadata string) (*SandboxCreateConnectCredentials, error) {
	resp, err := p.client.cpClient.SxSandboxCreateConnectToken(ctx, pb.SxSandboxCreateConnectTokenRequest_builder{
		SxId:         p.id,
		UserMetadata: userMetadata,
		Port:         &port,
	}.Build())
	if err != nil {
		return nil, err
	}
	return &SandboxCreateConnectCredentials{URL: resp.GetUrl(), Token: resp.GetToken()}, nil
}

func (p *sandboxImplPersistent) terminate(ctx context.Context) error {
	resp, err := p.client.cpClient.SxSandboxTerminate(ctx, pb.SxSandboxTerminateRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return err
	}
	p.applyMetadata(resp.GetSandbox(), nil, false)
	return nil
}

// pause stops the current session, which saves its state for the next resume,
// and optionally waits for it to stop.
//
// The session drains for up to drainTimeout first, or for the Sandbox's own
// drain timeout if drainTimeout is zero. It does nothing if the Sandbox is
// already paused. A paused Sandbox is never resumed in order to pause it.
func (p *sandboxImplPersistent) pause(ctx context.Context, drainTimeout time.Duration, wait bool) error {
	if err := p.checkNotTerminated(); err != nil {
		return err
	}
	var drainTimeoutSecs *uint32
	if drainTimeout != 0 {
		if drainTimeout < 0 || drainTimeout > persistentSandboxMaxDrainTimeout || drainTimeout%time.Second != 0 {
			return InvalidError{Exception: fmt.Sprintf("DrainTimeout must be a whole number of seconds between 1s and %v, got %v", persistentSandboxMaxDrainTimeout, drainTimeout)}
		}
		secs := uint32(drainTimeout / time.Second)
		drainTimeoutSecs = &secs
	}
	observed := p.currentSession()
	req := pb.SxSandboxPauseRequest_builder{SxId: p.id, DrainTimeoutSecs: drainTimeoutSecs}.Build()
	resp, err := retryWhileBusy(ctx, time.Now().Add(persistentPauseRetryTimeout), func() (*pb.SxSandboxPauseResponse, error) {
		return p.client.cpClient.SxSandboxPause(ctx, req, noCallRetries())
	})
	if err != nil {
		return err
	}
	p.applyMetadata(resp.GetSandbox(), observed, false)
	if !wait || !resp.HasSandboxId() {
		return nil
	}
	// Wait on the session the pause stops, even if another handle has resumed
	// the Sandbox since.
	_, err = newSandboxImplV2(p.client, resp.GetSandboxId(), sandboxImplParams{}).wait(ctx)
	return err
}

// resume starts a session from the latest saved state, unless one is already
// running.
func (p *sandboxImplPersistent) resume(ctx context.Context) error {
	p.sessionLookupMu.Lock()
	defer p.sessionLookupMu.Unlock()
	if err := p.checkNotTerminated(); err != nil {
		return err
	}
	req := pb.SxSandboxResumeRequest_builder{SxId: p.id}.Build()
	resp, err := retryWhileBusy(ctx, time.Now().Add(persistentResumeRetryTimeout), func() (*pb.SxSandboxResumeResponse, error) {
		return p.client.cpClient.SxSandboxResume(ctx, req, noCallRetries())
	})
	if err != nil {
		// A terminated Sandbox can't be resumed. The original error is kept
		// if the status lookup itself fails.
		if status.Code(err) == codes.FailedPrecondition || status.Code(err) == codes.Aborted {
			_ = p.refreshMetadata(ctx, p.currentSession())
			if terminated := p.checkNotTerminated(); terminated != nil {
				return terminated
			}
		}
		return err
	}
	p.applyMetadata(resp.GetSandbox(), nil, true)
	_, err = p.knownSession()
	return err
}

func (p *sandboxImplPersistent) close() {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
	if session := p.currentSession(); session != nil {
		session.close()
	}
}

func (p *sandboxImplPersistent) wait(ctx context.Context) (int, error) {
	for {
		result, err := p.poll(ctx)
		if err != nil {
			return 0, err
		}
		if result != nil {
			return *result, nil
		}
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(persistentWaitPollInterval):
		}
	}
}

func (p *sandboxImplPersistent) poll(ctx context.Context) (*int, error) {
	if !p.isTerminated() {
		if err := p.refreshMetadata(ctx, p.currentSession()); err != nil {
			return nil, err
		}
	}
	if p.isTerminated() {
		return getReturnCode(persistentTerminatedResult), nil
	}
	return nil, nil
}

func (p *sandboxImplPersistent) status(ctx context.Context) (*SandboxStatus, error) {
	return nil, InvalidError{Exception: "Status isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) waitForScheduling(ctx context.Context, timeout time.Duration) error {
	session, err := p.sessionForWork(ctx, false)
	if err != nil {
		return err
	}
	return session.waitForScheduling(ctx, timeout)
}

// tunnels are addressed by the persistent Sandbox, not a session, so they are
// served without a running session and never go stale across sessions.
func (p *sandboxImplPersistent) tunnels(ctx context.Context, _ time.Duration) (map[int]*Tunnel, error) {
	resp, err := p.client.cpClient.SxSandboxTunnelsList(ctx, pb.SxSandboxTunnelsListRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return nil, err
	}
	return tunnelsFromProtos(resp.GetTunnels()), nil
}

func (p *sandboxImplPersistent) getAppID(ctx context.Context) (string, error) {
	info, err := p.ensureMetadata(ctx)
	return info.GetAppId(), err
}

func (p *sandboxImplPersistent) logFilters(ctx context.Context) (logsFilters, error) {
	return logsFilters{SandboxID: p.id}, nil
}

// getExitSnapshot waits for the persistent Sandbox to be terminated. Pausing
// is not an exit: only termination produces its exit snapshot.
func (p *sandboxImplPersistent) getExitSnapshot(ctx context.Context, params *SandboxExperimentalGetExitSnapshotParams) (*Image, error) {
	var deadline time.Time
	hasDeadline := params != nil && params.Timeout != nil
	if hasDeadline {
		deadline = time.Now().Add(*params.Timeout)
	}
	for {
		result, err := p.poll(ctx)
		if err != nil {
			return nil, err
		}
		if result != nil {
			break
		}
		if hasDeadline && time.Now().Add(persistentWaitPollInterval).After(deadline) {
			return nil, TimeoutError{Exception: fmt.Sprintf("timed out waiting for exit snapshot for Sandbox %s", p.id)}
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(persistentWaitPollInterval):
		}
	}
	session := p.currentSession()
	if session == nil {
		return nil, InvalidError{Exception: fmt.Sprintf("Persistent Sandbox %s has no exit snapshot: it was terminated without a session.", p.id)}
	}
	sessionParams := &SandboxExperimentalGetExitSnapshotParams{}
	if hasDeadline {
		remaining := max(time.Until(deadline), 0)
		sessionParams.Timeout = &remaining
	}
	return session.getExitSnapshot(ctx, sessionParams)
}

func (p *sandboxImplPersistent) snapshotMemory(ctx context.Context) (*SandboxSnapshot, error) {
	return nil, InvalidError{Exception: "Memory snapshots aren't supported for persistent Sandboxes."}
}

func (p *sandboxImplPersistent) getCommandRouter(ctx context.Context) (string, *taskCommandRouterClient, error) {
	return p.commandRouter(ctx, false)
}

func (p *sandboxImplPersistent) commandRouter(ctx context.Context, sessionBound bool) (string, *taskCommandRouterClient, error) {
	if err := p.checkOpen(); err != nil {
		return "", nil, err
	}
	type router struct {
		taskID string
		client *taskCommandRouterClient
	}
	r, err := run(ctx, p, sessionBound, func(s *sandboxImplV2) (router, error) {
		taskID, client, err := s.getCommandRouter(ctx)
		return router{taskID, client}, err
	})
	return r.taskID, r.client, err
}

func (p *sandboxImplPersistent) waitUntilReady(ctx context.Context, timeout time.Duration) error {
	return runErr(ctx, p, false, func(s *sandboxImplV2) error { return s.waitUntilReady(ctx, timeout) })
}

func (p *sandboxImplPersistent) updateNetworkPolicy(ctx context.Context, params SandboxUpdateNetworkPolicyParams) error {
	return InvalidError{Exception: "Updating network access isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) updateOutboundPolicy(ctx context.Context, policy *ExperimentalOutboundPolicy) error {
	return InvalidError{Exception: "Updating the outbound policy isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) setOutboundPolicy(ctx context.Context, req *pb.SandboxSetOutboundPolicyRequest, opts ...grpc.CallOption) error {
	return InvalidError{Exception: "Setting the outbound policy isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) snapshotFilesystem(ctx context.Context, timeout, ttl time.Duration, containerID string) (*Image, error) {
	return run(ctx, p, containerID != "", func(s *sandboxImplV2) (*Image, error) {
		return s.snapshotFilesystem(ctx, timeout, ttl, containerID)
	})
}

func (p *sandboxImplPersistent) snapshotDirectory(ctx context.Context, path string, timeout, ttl time.Duration, params *SandboxSnapshotDirectoryParams) (*Image, error) {
	return run(ctx, p, false, func(s *sandboxImplV2) (*Image, error) {
		return s.snapshotDirectory(ctx, path, timeout, ttl, params)
	})
}

func (p *sandboxImplPersistent) mountImage(ctx context.Context, path string, image *Image, params *SandboxMountImageParams) error {
	return InvalidError{Exception: "Mounting images isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) unmountImage(ctx context.Context, path string) error {
	return InvalidError{Exception: "Mounting images isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) reloadVolumes(ctx context.Context, containerID string, timeout time.Duration) error {
	return runErr(ctx, p, containerID != "", func(s *sandboxImplV2) error {
		return s.reloadVolumes(ctx, containerID, timeout)
	})
}

func (p *sandboxImplPersistent) startExec(ctx context.Context, req *pb.TaskExecStartRequest) (*taskCommandRouterClient, error) {
	// A sidecar container doesn't carry over to a replacement session.
	sessionBound := req.GetContainerId() != ""
	session, err := p.sessionForWork(ctx, sessionBound)
	if err != nil {
		return nil, err
	}
	for resumesLeft := maxResumesPerOperation; ; resumesLeft-- {
		router, neverStarted, err := startExecOn(ctx, session, req)
		if err == nil || resumesLeft == 0 || !neverStarted {
			return router, err
		}
		session, err = p.sessionAfterError(ctx, session, err, sessionBound)
		if err != nil {
			return router, err
		}
	}
}

// startExecOn starts the exec on session. neverStarted reports whether a
// failed command is known not to have started, so that another session can
// safely run it.
func startExecOn(ctx context.Context, session *sandboxImplV2, req *pb.TaskExecStartRequest) (router *taskCommandRouterClient, neverStarted bool, err error) {
	taskID, router, err := session.getCommandRouter(ctx)
	if err != nil {
		var closed ClientClosedError
		return nil, !errors.As(err, &closed), err
	}
	req.SetTaskId(taskID)
	_, err = router.ExecStart(ctx, req)
	neverStarted = err != nil && (hasShuttingDownMarker(err) || requestNotStarted(err) || status.Code(err) == codes.NotFound)
	return router, neverStarted, err
}

func (p *sandboxImplPersistent) createSidecar(ctx context.Context, in sidecarCreateInputs) (sidecarCreateResult, error) {
	return run(ctx, p, false, func(s *sandboxImplV2) (sidecarCreateResult, error) { return s.createSidecar(ctx, in) })
}
