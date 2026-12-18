package test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net"
	"sync"
	"testing"
	"time"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
)

// A local worker over a real socket, with the control plane mocked, entered
// where callers enter: Sandbox.Exec. Tests that care what happens between the
// caller and the wire need to start here, since that is exactly what a test
// starting further down cannot see.

const (
	fakeWorkerSandboxID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
	fakeWorkerTaskID    = "ta-01ARZ3NDEKTSV4RRFFQ69G5FAV"
)

var fakeWorkerOutput = []byte("line-0\nline-1\nline-2\nline-3\nline-4\n")

func TestRecoveredOutputReturnsRawBytes(t *testing.T) {
	g := gomega.NewWithT(t)
	output := "🙂\xff"
	_, _, sandbox, _ := startFakeWorkerWithClient(t, fakeWorkerOpts{output: []byte(output), outputEOF: true})
	t.Cleanup(func() { g.Expect(sandbox.Detach()).To(gomega.Succeed()) })
	original, err := sandbox.Exec(t.Context(), []string{"echo"}, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())

	recovered, err := sandbox.Processes.Get(t.Context(), original.ProcessID(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	t.Cleanup(func() { g.Expect(recovered.Stdout.Close()).To(gomega.Succeed()) })
	reader, ok := recovered.Stdout.(modal.ExecOutputReader)
	g.Expect(ok).To(gomega.BeTrue())
	first := make([]byte, 1)
	_, err = io.ReadFull(reader, first)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(reader.Tell()).To(gomega.Equal(int64(1)))
	got, err := io.ReadAll(reader)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(string(append(first, got...))).To(gomega.Equal(output))
	g.Expect(reader.Tell()).To(gomega.Equal(int64(len(output))))
}

func TestContainerProcessRecoveryWithExpiredRouterAccess(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	mock := newGRPCMockClient(t)
	t.Cleanup(mock.Close)
	grpcmock.HandleUnary(mock, "SandboxGetTaskIdV2",
		func(*pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
			return pb.SandboxGetTaskIdResponse_builder{TaskId: proto.String(fakeWorkerTaskID)}.Build(), nil
		})
	grpcmock.HandleUnary(mock, "SandboxGetCommandRouterAccess",
		func(*pb.SandboxGetCommandRouterAccessRequest) (*pb.SandboxGetCommandRouterAccessResponse, error) {
			return nil, status.Error(codes.FailedPrecondition, "sandbox has already finished")
		})
	sandbox, err := mock.Sandboxes.FromID(t.Context(), fakeWorkerSandboxID, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	t.Cleanup(func() { g.Expect(sandbox.Detach()).To(gomega.Succeed()) })
	_, err = sandbox.Processes.Get(t.Context(), "ex-00000000-0000-0000-0000-000000000000", nil)
	g.Expect(err).To(gomega.Equal(modal.NotFoundError{
		Exception: "container process not found in this Sandbox or has expired",
	}))
	g.Expect(mock.AssertExhausted()).To(gomega.Succeed())
}

func TestContainerProcessRecovery(t *testing.T) {
	g := gomega.NewWithT(t)
	router, _, sandbox, mock := startFakeWorkerWithClient(t, fakeWorkerOpts{outputEOF: true, channelIdleTimeout: "0"})
	t.Cleanup(func() { g.Expect(sandbox.Detach()).To(gomega.Succeed()) })
	original, err := sandbox.Exec(t.Context(), []string{"cat"}, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	_, err = original.Stdin.Write([]byte("first "))
	g.Expect(err).NotTo(gomega.HaveOccurred())

	resumed, err := mock.Sandboxes.FromID(t.Context(), sandbox.SandboxID, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	t.Cleanup(func() { g.Expect(resumed.Detach()).To(gomega.Succeed()) })
	recovered, err := resumed.Processes.Get(t.Context(), original.ProcessID(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(recovered.ProcessID()).To(gomega.Equal(original.ProcessID()))
	_, err = recovered.Stdin.Write([]byte("second"))
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(recovered.Stdin.Close()).To(gomega.Succeed())
	exitCode, err := recovered.Wait(t.Context(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(7))
	t.Cleanup(func() { g.Expect(recovered.Stdout.Close()).To(gomega.Succeed()) })
	suffix, err := io.ReadAll(recovered.Stdout)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(suffix).To(gomega.Equal(fakeWorkerOutput))
	g.Expect(resumed.Detach()).To(gomega.Succeed())
	_, err = recovered.Wait(t.Context(), nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(modal.ClientClosedError{}))

	closed, err := sandbox.Processes.Get(t.Context(), original.ProcessID(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	_, err = closed.Stdin.Write([]byte("ignored"))
	g.Expect(err).To(gomega.MatchError("stdin already closed"))
	exitCode, err = closed.Wait(t.Context(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(exitCode).To(gomega.Equal(7))

	g.Expect(original.ProcessID()).To(gomega.MatchRegexp("^ex-[0-9a-f]{32}$"))
	_, err = sandbox.Processes.Get(t.Context(), "my-process", nil)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("expected a process ID starting with 'ex-'")))
	_, err = sandbox.Processes.Get(t.Context(), "ex-00000000-0000-0000-0000-000000000000", nil)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("not found in this Sandbox or has expired")))
	router.mu.Lock()
	g.Expect(router.starts).To(gomega.Equal(1))
	g.Expect(router.stdinStatuses).To(gomega.Equal(3))
	g.Expect(router.accessTaskIDs).To(gomega.Equal([]string{"", ""}))
	for _, state := range router.execs {
		g.Expect(string(state.data)).To(gomega.Equal("first second"))
		g.Expect(state.closed).To(gomega.BeTrue())
	}
	clear(router.execs)
	router.mu.Unlock()
	_, err = sandbox.Processes.Get(t.Context(), original.ProcessID(), nil)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("not found in this Sandbox or has expired")))
}

func TestExecOutputSeek(t *testing.T) {
	g := gomega.NewWithT(t)
	output := []byte("😀\xff\x00raw bytes")
	_, _, sandbox, mock := startFakeWorkerWithClient(t, fakeWorkerOpts{output: output, outputEOF: true})
	process, err := sandbox.Exec(t.Context(), []string{"echo"}, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	original, ok := process.Stdout.(modal.ExecOutputReader)
	g.Expect(ok).To(gomega.BeTrue())
	prefix := make([]byte, 1)
	_, err = io.ReadFull(original, prefix)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(prefix).To(gomega.Equal(output[:1]))
	checkpoint := original.Tell()
	g.Expect(original.Close()).To(gomega.Succeed())
	resumed, err := mock.Sandboxes.FromID(t.Context(), sandbox.SandboxID, nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	t.Cleanup(func() { g.Expect(resumed.Detach()).To(gomega.Succeed()) })
	recovered, err := resumed.Processes.Get(t.Context(), process.ProcessID(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	reader, ok := recovered.Stdout.(modal.ExecOutputReader)
	g.Expect(ok).To(gomega.BeTrue())
	t.Cleanup(func() { g.Expect(reader.Close()).To(gomega.Succeed()) })
	g.Expect(reader.Seek(2)).To(gomega.Succeed())
	err = reader.Seek(-1)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("non-negative")))
	g.Expect(reader.Tell()).To(gomega.Equal(int64(2)))
	g.Expect(reader.Seek(checkpoint)).To(gomega.Succeed())
	g.Expect(reader.Tell()).To(gomega.Equal(int64(1)))
	buf := make([]byte, 1)
	_, err = io.ReadFull(reader, buf)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(buf).To(gomega.Equal(output[1:2]))
	g.Expect(reader.Tell()).To(gomega.Equal(int64(2)))
	g.Expect(reader.Seek(4)).To(gomega.Succeed())
	g.Expect(reader.Tell()).To(gomega.Equal(int64(4)))
	_, err = io.ReadFull(reader, buf)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(buf).To(gomega.Equal(output[4:5]))
	g.Expect(reader.Seek(2)).To(gomega.Succeed())
	data, err := io.ReadAll(reader)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(data).To(gomega.Equal(output[2:]))
	g.Expect(reader.Tell()).To(gomega.Equal(int64(len(output))))
	_, err = reader.Read(buf)
	g.Expect(err).To(gomega.MatchError(io.EOF))
	g.Expect(reader.Seek(0)).To(gomega.Succeed())
	g.Expect(reader.Tell()).To(gomega.Equal(int64(0)))
	_, err = reader.Read(buf)
	g.Expect(err).To(gomega.MatchError(modal.InvalidError{Exception: "Cannot read: this output stream has already been fully consumed"}))
	stderr := recovered.Stderr.(modal.ExecOutputReader)
	t.Cleanup(func() { g.Expect(stderr.Close()).To(gomega.Succeed()) })
	g.Expect(stderr.Seek(int64(len(output) + 1))).To(gomega.Succeed())
	_, err = stderr.Read(buf)
	g.Expect(err).To(gomega.MatchError(io.EOF))
	data, err = io.ReadAll(process.Stderr)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(data).To(gomega.Equal(output))
	closed := process.Stdout.(modal.ExecOutputReader)
	g.Expect(closed.Close()).To(gomega.Succeed())
	g.Expect(closed.Seek(42)).To(gomega.Succeed())
	g.Expect(closed.Tell()).To(gomega.Equal(int64(42)))
	_, err = closed.Read(buf)
	g.Expect(err).To(gomega.MatchError(modal.InvalidError{Exception: "Cannot read: this output stream has already been fully consumed"}))
	g.Expect(process.Stderr.Close()).To(gomega.Succeed())
}

// fakeWorkerRouter serves exec stdio from a byte offset, the way a worker seeks
// its stdio file, and records the offset each read asked for.
type fakeWorkerRouter struct {
	pb.UnimplementedTaskCommandRouterServer
	// What the exec prints, in full. Once it has all been sent the stream stays
	// open with nothing more on it, as it does for an exec still running.
	output []byte
	// When set, how many chunks one stream will serve before it stops sending
	// and simply holds open. A reader wanting more has to reopen, which is what
	// makes resuming at an offset observable.
	chunksPerStream int
	outputGate      <-chan struct{}
	outputEOF       bool
	mu              sync.Mutex
	offsets         []uint64
	sandboxOffsets  []uint64
	accessTaskIDs   []string
	execs           map[string]*fakeExecInput
	starts          int
	stdinStatuses   int
	// What TaskExecWait answers. When nil, the exec exits with code 7.
	execExit      *pb.TaskExecWaitResponse
	startRequests []*pb.TaskExecStartRequest
	sandboxStdin  []byte
	reloads       []*pb.TaskReloadVolumesRequest
}

type fakeExecInput struct {
	data   []byte
	closed bool
}

func (s *fakeWorkerRouter) TaskExecStart(
	ctx context.Context,
	req *pb.TaskExecStartRequest,
) (*pb.TaskExecStartResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.starts++
	s.startRequests = append(s.startRequests, req)
	s.execs[req.GetExecId()] = &fakeExecInput{}
	return pb.TaskExecStartResponse_builder{}.Build(), nil
}

func (s *fakeWorkerRouter) TaskExecStdinStatus(_ context.Context, req *pb.TaskExecStdinStatusRequest) (*pb.TaskExecStdinStatusResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stdinStatuses++
	state := s.execs[req.GetExecId()]
	if req.GetTaskId() != fakeWorkerTaskID || state == nil {
		return nil, status.Error(codes.FailedPrecondition, "Exec already completed")
	}
	return pb.TaskExecStdinStatusResponse_builder{NumBytesWritten: uint64(len(state.data)), Closed: state.closed}.Build(), nil
}

func (s *fakeWorkerRouter) TaskExecStdinWrite(_ context.Context, req *pb.TaskExecStdinWriteRequest) (*pb.TaskExecStdinWriteResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	state := s.execs[req.GetExecId()]
	if state == nil || state.closed || req.GetOffset() != uint64(len(state.data)) {
		return nil, status.Error(codes.FailedPrecondition, "unexpected stdin write")
	}
	state.data = append(state.data, req.GetData()...)
	state.closed = req.GetEof()
	return pb.TaskExecStdinWriteResponse_builder{}.Build(), nil
}

func (s *fakeWorkerRouter) TaskExecWait(context.Context, *pb.TaskExecWaitRequest) (*pb.TaskExecWaitResponse, error) {
	if s.execExit != nil {
		return s.execExit, nil
	}
	return pb.TaskExecWaitResponse_builder{Code: proto.Int32(7)}.Build(), nil
}

func (s *fakeWorkerRouter) TaskExecStdioRead(
	req *pb.TaskExecStdioReadRequest,
	stream grpc.ServerStreamingServer[pb.TaskExecStdioReadResponse],
) error {
	offset := req.GetOffset()
	s.mu.Lock()
	s.offsets = append(s.offsets, offset)
	s.mu.Unlock()
	if s.outputGate != nil {
		select {
		case <-s.outputGate:
		case <-stream.Context().Done():
			return stream.Context().Err()
		}
	}

	sent := 0
	for offset < uint64(len(s.output)) {
		if s.chunksPerStream > 0 && sent == s.chunksPerStream {
			break
		}
		sent++
		end := min(offset+7, uint64(len(s.output)))
		if err := stream.Send(pb.TaskExecStdioReadResponse_builder{
			Data: s.output[offset:end],
		}.Build()); err != nil {
			return err
		}
		offset = end
	}
	if s.outputEOF {
		return nil
	}
	// Hold the stream open, as a worker does for an exec still running.
	<-stream.Context().Done()
	return stream.Context().Err()
}

// SandboxStdioReadV2 serves a V2 Sandbox's own stdio, which comes from the
// command router rather than the control plane.
func (s *fakeWorkerRouter) SandboxStdioReadV2(
	req *pb.SandboxStdioReadV2Request,
	stream grpc.ServerStreamingServer[pb.SandboxStdioReadV2Response],
) error {
	offset := req.GetOffset()
	s.mu.Lock()
	s.sandboxOffsets = append(s.sandboxOffsets, offset)
	s.mu.Unlock()
	if s.outputGate != nil {
		select {
		case <-s.outputGate:
		case <-stream.Context().Done():
			return stream.Context().Err()
		}
	}

	sent := 0
	for offset < uint64(len(s.output)) {
		if s.chunksPerStream > 0 && sent == s.chunksPerStream {
			break
		}
		sent++
		end := min(offset+7, uint64(len(s.output)))
		if err := stream.Send(pb.SandboxStdioReadV2Response_builder{
			Data:           s.output[offset:end],
			StartingOffset: offset,
		}.Build()); err != nil {
			return err
		}
		offset = end
	}
	if s.outputEOF {
		return nil
	}
	// Hold the stream open, as it stays open for a Sandbox still running.
	<-stream.Context().Done()
	return stream.Context().Err()
}

func (s *fakeWorkerRouter) SandboxStdinWriteV2(_ context.Context, req *pb.SandboxStdinWriteV2Request) (*pb.SandboxStdinWriteV2Response, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sandboxStdin = append(s.sandboxStdin, req.GetData()...)
	return pb.SandboxStdinWriteV2Response_builder{}.Build(), nil
}

func (s *fakeWorkerRouter) SandboxWaitUntilReady(context.Context, *pb.SandboxWaitUntilReadyTcrRequest) (*pb.SandboxWaitUntilReadyTcrResponse, error) {
	return pb.SandboxWaitUntilReadyTcrResponse_builder{}.Build(), nil
}

func (s *fakeWorkerRouter) TaskReloadVolumes(_ context.Context, req *pb.TaskReloadVolumesRequest) (*pb.TaskReloadVolumesResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.reloads = append(s.reloads, req)
	return pb.TaskReloadVolumesResponse_builder{}.Build(), nil
}

// lastExecStart returns the TaskExecStart request of the most recent exec.
func (s *fakeWorkerRouter) lastExecStart() *pb.TaskExecStartRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.startRequests[len(s.startRequests)-1]
}

func (s *fakeWorkerRouter) sandboxRequestedOffsets() []uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]uint64(nil), s.sandboxOffsets...)
}

func (s *fakeWorkerRouter) requestedOffsets() []uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]uint64(nil), s.offsets...)
}

// countingListener reports how many connections the server currently holds,
// which is the only way to tell a released connection from a quiet one.
type countingListener struct {
	net.Listener
	mu   sync.Mutex
	live int
}

func (l *countingListener) Accept() (net.Conn, error) {
	conn, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	l.live++
	l.mu.Unlock()
	return &countingConn{Conn: conn, listener: l}, nil
}

func (l *countingListener) Live() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.live
}

type countingConn struct {
	net.Conn
	listener *countingListener
	once     sync.Once
}

func (c *countingConn) Close() error {
	c.once.Do(func() {
		c.listener.mu.Lock()
		c.listener.live--
		c.listener.mu.Unlock()
	})
	return c.Conn.Close()
}

func mockRouterJWT() string {
	header := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"HS256","typ":"JWT"}`))
	payload, _ := json.Marshal(map[string]any{"exp": time.Now().Unix() + 3600})
	return header + "." + base64.RawURLEncoding.EncodeToString(payload) + ".signature"
}

// startFakeWorker serves a router on a real socket and points a mocked control
// plane at it, returning a Sandbox reached the way a caller reaches one.
func startFakeWorker(t *testing.T) (*fakeWorkerRouter, *countingListener, *modal.Sandbox) {
	t.Helper()
	return startFakeWorkerWith(t, fakeWorkerOpts{})
}

// startFakeWorkerPrinting is startFakeWorker for a test that needs to say what
// the exec prints - notably how many chunks it arrives in.
func startFakeWorkerPrinting(t *testing.T, output []byte) (*fakeWorkerRouter, *countingListener, *modal.Sandbox) {
	t.Helper()
	return startFakeWorkerWith(t, fakeWorkerOpts{output: output})
}

// fakeWorkerOpts is what a test wants to vary about the worker it talks to.
// A zero field takes the default: fakeWorkerOutput, and whatever timeouts the
// SDK ships with.
type fakeWorkerOpts struct {
	output     []byte
	outputGate <-chan struct{}
	outputEOF  bool
	// Written to the environment as the SDK reads it, so "0" is meaningfully
	// different from unset.
	channelIdleTimeout string
	// Chunks one stream will serve before it holds open without sending more.
	chunksPerStream int
	execExit        *pb.TaskExecWaitResponse
}

func startFakeWorkerWith(t *testing.T, opts fakeWorkerOpts) (*fakeWorkerRouter, *countingListener, *modal.Sandbox) {
	t.Helper()
	router, listener, sandbox, _ := startFakeWorkerWithClient(t, opts)
	return router, listener, sandbox
}

func startFakeWorkerWithClient(t *testing.T, opts fakeWorkerOpts) (*fakeWorkerRouter, *countingListener, *modal.Sandbox, *grpcmock.MockClient) {
	t.Helper()
	g := gomega.NewWithT(t)

	output := opts.output
	if output == nil {
		output = fakeWorkerOutput
	}

	if opts.channelIdleTimeout != "" {
		t.Setenv("MODAL_SANDBOX_CHANNEL_IDLE_TIMEOUT", opts.channelIdleTimeout)
	}

	// Read when the client builds its profile, so both must be set first. A
	// localhost server URL is what makes the SDK dial the router without TLS.
	t.Setenv("MODAL_SERVER_URL", "http://127.0.0.1:1")

	router := &fakeWorkerRouter{
		output: output, chunksPerStream: opts.chunksPerStream, outputGate: opts.outputGate, outputEOF: opts.outputEOF,
		execExit: opts.execExit, execs: make(map[string]*fakeExecInput),
	}
	raw, err := net.Listen("tcp", "127.0.0.1:0")
	g.Expect(err).ToNot(gomega.HaveOccurred())
	listener := &countingListener{Listener: raw}

	server := grpc.NewServer()
	pb.RegisterTaskCommandRouterServer(server, router)
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(server.Stop)

	routerURL := "https://" + raw.Addr().String()
	mock := newGRPCMockClient(t)
	for range 2 {
		grpcmock.HandleUnary(mock, "SandboxGetTaskIdV2",
			func(req *pb.SandboxGetTaskIdRequest) (*pb.SandboxGetTaskIdResponse, error) {
				return pb.SandboxGetTaskIdResponse_builder{TaskId: proto.String(fakeWorkerTaskID)}.Build(), nil
			})
	}
	grpcmock.HandleUnary(mock, "SandboxTerminateV2",
		func(req *pb.SandboxTerminateRequest) (*pb.SandboxTerminateResponse, error) {
			return pb.SandboxTerminateResponse_builder{}.Build(), nil
		})
	for range 6 {
		grpcmock.HandleUnary(mock, "SandboxGetCommandRouterAccess",
			func(req *pb.SandboxGetCommandRouterAccessRequest) (*pb.SandboxGetCommandRouterAccessResponse, error) {
				router.mu.Lock()
				router.accessTaskIDs = append(router.accessTaskIDs, req.GetTaskId())
				router.mu.Unlock()
				return pb.SandboxGetCommandRouterAccessResponse_builder{
					Url: routerURL,
					Jwt: mockRouterJWT(),
				}.Build(), nil
			})
	}

	sandbox, err := mock.Sandboxes.FromID(t.Context(), fakeWorkerSandboxID, nil)
	g.Expect(err).ToNot(gomega.HaveOccurred())
	// Closing the client gives back the connection the Sandbox opened, which the
	// package's goroutine-leak check would otherwise flag.
	t.Cleanup(mock.Close)
	return router, listener, sandbox, mock
}
