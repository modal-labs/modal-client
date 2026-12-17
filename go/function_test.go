package modal

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fxamacker/cbor/v2"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/timestamppb"
)

func TestShouldUpload(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	const maxObjectSize = 2 * 1024 * 1024 // 2 MiB
	const maxAsyncObjectSize = 8 * 1024   // 8 KiB
	sync := pb.FunctionCallInvocationType_FUNCTION_CALL_INVOCATION_TYPE_SYNC
	async := pb.FunctionCallInvocationType_FUNCTION_CALL_INVOCATION_TYPE_ASYNC

	// Sync invocations only use the sync threshold, even above the async threshold.
	g.Expect(shouldUpload(maxAsyncObjectSize+1, maxObjectSize, maxAsyncObjectSize, sync)).To(gomega.BeFalse())
	// Exactly at the threshold should not upload (strict greater-than).
	g.Expect(shouldUpload(maxObjectSize, maxObjectSize, maxAsyncObjectSize, sync)).To(gomega.BeFalse())
	// Above the sync threshold should upload.
	g.Expect(shouldUpload(maxObjectSize+1, maxObjectSize, maxAsyncObjectSize, sync)).To(gomega.BeTrue())

	// Async invocations use the smaller async threshold.
	g.Expect(shouldUpload(maxAsyncObjectSize, maxObjectSize, maxAsyncObjectSize, async)).To(gomega.BeFalse())
	g.Expect(shouldUpload(maxAsyncObjectSize+1, maxObjectSize, maxAsyncObjectSize, async)).To(gomega.BeTrue())
	g.Expect(shouldUpload(maxObjectSize+1, maxObjectSize, maxAsyncObjectSize, async)).To(gomega.BeTrue())
}

func TestFunctionWithOptions(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	cpu := 2.0
	cpuLimit := 4.5
	routingRegion := "us-east"

	echoWithOptions := echo.WithOptions(&FunctionWithOptionsParams{
		CPU:           &cpu,
		CPULimit:      &cpuLimit,
		RoutingRegion: &routingRegion,
	})

	g.Expect(echoWithOptions.options).To(gomega.Equal(&functionOptions{
		cpu:           &cpu,
		cpuLimit:      &cpuLimit,
		routingRegion: &routingRegion,
	}))
}

func TestFunctionWithConcurrency(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	params := FunctionWithConcurrencyParams{
		MaxInputs: 10,
	}

	echoWithOptions := echo.WithConcurrency(&params)

	g.Expect(echoWithOptions.options).To(gomega.Equal(&functionOptions{
		maxConcurrentInputs: &params.MaxInputs,
	}))
}

func TestFunctionWithBatching(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	params := FunctionWithBatchingParams{
		MaxBatchSize: 10,
		Wait:         10 * time.Second,
	}

	echoWithOptions := echo.WithBatching(&params)

	g.Expect(echoWithOptions.options).To(gomega.Equal(&functionOptions{
		batchMaxSize: &params.MaxBatchSize,
		batchWait:    &params.Wait,
	}))
}

func TestFunctionWithOptionsSuccessive(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	cpu := 2.0
	cpuLimit := 4.5

	echoWithOptions := echo.
		WithOptions(&FunctionWithOptionsParams{CPU: &cpu}).
		WithOptions(&FunctionWithOptionsParams{CPULimit: &cpuLimit})

	g.Expect(echoWithOptions.options).To(gomega.Equal(&functionOptions{
		cpu:      &cpu,
		cpuLimit: &cpuLimit,
	}))
}

func TestDynamicFunctionConfigurationE2E(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	cpu := 2.0
	cpuLimit := 4.5
	options := FunctionWithOptionsParams{
		CPU:      &cpu,
		CPULimit: &cpuLimit,
	}

	concurrency := FunctionWithConcurrencyParams{
		MaxInputs: 10,
	}

	batching := FunctionWithBatchingParams{
		MaxBatchSize: 10,
		Wait:         10 * time.Second,
	}

	configured := echo.WithOptions(&options).WithConcurrency(&concurrency).WithBatching(&batching)

	g.Expect(configured.options).To(gomega.Equal(
		&functionOptions{
			cpu:      &cpu,
			cpuLimit: &cpuLimit,

			maxConcurrentInputs: &concurrency.MaxInputs,

			batchMaxSize: &batching.MaxBatchSize,
			batchWait:    &batching.Wait,
		},
	))

	g.Expect(&echo).ToNot(gomega.Equal(&configured))
	g.Expect(echo.options).To(gomega.Equal(&functionOptions{}))
}

func TestInstance(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mc := newEnvironmentServiceTestClient(t, &echoFunctionMockClient{g: g})

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	if err != nil {
		t.Fatalf("Failed to get Function: %v", err)
	}

	cpu := 2.0

	configuredEcho, err := echo.
		WithOptions(&FunctionWithOptionsParams{CPU: &cpu}).
		WithBatching(&FunctionWithBatchingParams{MaxBatchSize: 10}).
		WithConcurrency(&FunctionWithConcurrencyParams{MaxInputs: 10}).
		Instance(ctx)

	g.Expect(err).To(gomega.BeNil())
	g.Expect(configuredEcho.FunctionID).To(gomega.Not(gomega.BeEquivalentTo(echo.FunctionID)))
}

// echoFunctionMockClient serves the control-plane RPCs used to look up,
// configure and call libmodal-test-support/echo_string.
type echoFunctionMockClient struct {
	pb.ModalClientClient
	g             *gomega.WithT
	inputPlaneURL *string
	// boundFunction is returned by FunctionGetById for the Function bound by FunctionBindParams.
	boundFunction *pb.Function
	bindRequest   *pb.FunctionBindParamsRequest
	input         *pb.FunctionInput
}

func (m *echoFunctionMockClient) FunctionGet(_ context.Context, req *pb.FunctionGetRequest, _ ...grpc.CallOption) (*pb.FunctionGetResponse, error) {
	m.g.Expect(req.GetAppName()).To(gomega.Equal("libmodal-test-support"))
	m.g.Expect(req.GetObjectTag()).To(gomega.Equal("echo_string"))
	return pb.FunctionGetResponse_builder{
		FunctionId: "fu-echo",
		HandleMetadata: pb.FunctionHandleMetadata_builder{
			SupportedInputFormats: []pb.DataFormat{pb.DataFormat_DATA_FORMAT_CBOR},
			InputPlaneUrl:         m.inputPlaneURL,
		}.Build(),
		Function: pb.FunctionData_builder{
			RankedFunctions: []*pb.FunctionData_RankedFunction{
				pb.FunctionData_RankedFunction_builder{Function: pb.Function_builder{
					ImageId:            "im-echo",
					TimeoutSecs:        300,
					StartupTimeoutSecs: 300,
				}.Build()}.Build(),
			},
		}.Build(),
	}.Build(), nil
}

func (m *echoFunctionMockClient) FunctionBindParams(_ context.Context, req *pb.FunctionBindParamsRequest, _ ...grpc.CallOption) (*pb.FunctionBindParamsResponse, error) {
	m.g.Expect(req.GetFunctionId()).To(gomega.Equal("fu-echo"))
	m.bindRequest = req
	return pb.FunctionBindParamsResponse_builder{
		BoundFunctionId: "fu-echo-bound",
		HandleMetadata: pb.FunctionHandleMetadata_builder{
			SupportedInputFormats: []pb.DataFormat{pb.DataFormat_DATA_FORMAT_CBOR},
		}.Build(),
	}.Build(), nil
}

func (m *echoFunctionMockClient) FunctionGetById(_ context.Context, req *pb.FunctionGetByIdRequest, _ ...grpc.CallOption) (*pb.FunctionGetByIdResponse, error) { //nolint:staticcheck // name must match the generated ModalClientClient method.
	m.g.Expect(req.GetFunctionId()).To(gomega.Equal("fu-echo-bound"))
	m.g.Expect(m.boundFunction).NotTo(gomega.BeNil())
	return pb.FunctionGetByIdResponse_builder{
		Function: pb.FunctionData_builder{
			RankedFunctions: []*pb.FunctionData_RankedFunction{
				pb.FunctionData_RankedFunction_builder{Function: m.boundFunction}.Build(),
			},
		}.Build(),
	}.Build(), nil
}

func (m *echoFunctionMockClient) SecretGetOrCreate(_ context.Context, req *pb.SecretGetOrCreateRequest, _ ...grpc.CallOption) (*pb.SecretGetOrCreateResponse, error) {
	if req.GetObjectCreationType() == pb.ObjectCreationType_OBJECT_CREATION_TYPE_EPHEMERAL {
		m.g.Expect(req.GetEnvDict()).To(gomega.Equal(map[string]string{"ENV": "true"}))
		return pb.SecretGetOrCreateResponse_builder{SecretId: "st-env"}.Build(), nil
	}
	m.g.Expect(req.GetDeploymentName()).To(gomega.Equal("libmodal-test-secret"))
	return pb.SecretGetOrCreateResponse_builder{SecretId: "st-test-secret"}.Build(), nil
}

func (m *echoFunctionMockClient) VolumeGetOrCreate(_ context.Context, req *pb.VolumeGetOrCreateRequest, _ ...grpc.CallOption) (*pb.VolumeGetOrCreateResponse, error) {
	m.g.Expect(req.GetDeploymentName()).To(gomega.Equal("libmodal-example-volume"))
	return pb.VolumeGetOrCreateResponse_builder{VolumeId: "vo-example-volume"}.Build(), nil
}

func (m *echoFunctionMockClient) AttemptStart(_ context.Context, req *pb.AttemptStartRequest, _ ...grpc.CallOption) (*pb.AttemptStartResponse, error) {
	m.g.Expect(req.GetFunctionId()).To(gomega.Equal("fu-echo"))
	m.input = req.GetInput().GetInput()
	return pb.AttemptStartResponse_builder{AttemptToken: "at-echo"}.Build(), nil
}

func (m *echoFunctionMockClient) AttemptAwait(_ context.Context, req *pb.AttemptAwaitRequest, _ ...grpc.CallOption) (*pb.AttemptAwaitResponse, error) {
	m.g.Expect(req.GetAttemptToken()).To(gomega.Equal("at-echo"))
	var payload []any
	m.g.Expect(cbor.Unmarshal(m.input.GetArgs(), &payload)).To(gomega.Succeed())
	args, ok := payload[0].([]any)
	m.g.Expect(ok).To(gomega.BeTrue())
	data, err := cbor.Marshal(fmt.Sprintf("output: %s", args[0]))
	m.g.Expect(err).NotTo(gomega.HaveOccurred())
	return pb.AttemptAwaitResponse_builder{Output: pb.FunctionGetOutputsItem_builder{
		Result:     pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS, Data: data}.Build(),
		DataFormat: pb.DataFormat_DATA_FORMAT_CBOR,
	}.Build()}.Build(), nil
}

func TestFunctionCallInputPlane(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	inputPlaneURL := "https://input-plane.test"
	mock := &echoFunctionMockClient{g: g, inputPlaneURL: &inputPlaneURL}
	mc := newEnvironmentServiceTestClient(t, mock)
	mc.ipClients[inputPlaneURL] = &clientWithConn{ModalClientClient: mock}

	function, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	result, err := function.Remote(ctx, []any{"hello"}, nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(result).Should(gomega.Equal("output: hello"))
}

type statsMockClient struct {
	pb.ModalClientClient
	handler func(context.Context, *pb.FunctionGetTimeRangeStatsRequest) (*pb.FunctionGetTimeRangeStatsResponse, error)
}

func (m *statsMockClient) FunctionGetTimeRangeStats(ctx context.Context, req *pb.FunctionGetTimeRangeStatsRequest, _ ...grpc.CallOption) (*pb.FunctionGetTimeRangeStatsResponse, error) {
	return m.handler(ctx, req)
}

func TestFunctionStats(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	since := time.Date(2026, 9, 1, 0, 0, 0, 123000000, time.UTC)
	until := since.Add(time.Hour)
	distribution := pb.StatsPercentileDistribution_builder{Unit: "seconds", Percentiles: []*pb.StatsPercentile{pb.StatsPercentile_builder{PercentileBasisPoints: 9990, Value: 1.5}.Build()}}.Build()
	mock := &statsMockClient{handler: func(ctx context.Context, req *pb.FunctionGetTimeRangeStatsRequest) (*pb.FunctionGetTimeRangeStatsResponse, error) {
		g.Expect(ctx).To(gomega.Equal(t.Context()))
		g.Expect(req.GetFunctionId()).To(gomega.Equal("fu-stats"))
		g.Expect(req.GetSince().AsTime()).To(gomega.Equal(since))
		g.Expect(req.GetUntil().AsTime()).To(gomega.Equal(until))
		g.Expect(req.GetContainerId()).To(gomega.Equal("ta-container"))
		g.Expect(req.GetRollup()).To(gomega.BeTrue())
		return pb.FunctionGetTimeRangeStatsResponse_builder{Since: timestamppb.New(since), Until: timestamppb.New(until), InputSuccessCount: 10, InputFailureCount: 2, InputTimeoutCount: 3, InputRunningAtEndCount: 4, ContainerStartedCount: 5, ContainerErrorCount: 6, ContainerCreatingAtEndCount: 7, VariantCount: 8, InputPercentileStats: map[string]*pb.StatsPercentileDistribution{"execution_time": distribution}, ContainerPercentileStats: map[string]*pb.StatsPercentileDistribution{"custom_metric": distribution}}.Build(), nil
	}}
	f := &Function{FunctionID: "fu-stats", client: &Client{cpClient: &clientWithConn{ModalClientClient: mock}}}
	result, err := f.Stats(t.Context(), &FunctionStatsParams{Since: &since, Until: &until, Container: "ta-container", AllVariants: true})
	g.Expect(err).NotTo(gomega.HaveOccurred())
	converted := StatsPercentileDistribution{Unit: "seconds", Percentiles: []StatsPercentile{{Percentile: 99.9, Value: 1.5}}}
	g.Expect(result).To(gomega.Equal(&FunctionStats{Since: since, Until: until, InputSuccessCount: 10, InputFailureCount: 2, InputTimeoutCount: 3, InputRunningAtEndCount: 4, ContainerStartedCount: 5, ContainerErrorCount: 6, ContainerCreatingAtEndCount: 7, VariantCount: 8, AllVariants: true, InputPercentileStats: map[string]StatsPercentileDistribution{"execution_time": converted}, ContainerPercentileStats: map[string]StatsPercentileDistribution{"custom_metric": converted}}))
}

func TestFunctionStatsDefaultsAndErrors(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	until := time.Date(2026, 9, 1, 0, 0, 0, 0, time.UTC)
	for _, params := range []*FunctionStatsParams{nil, {Until: &until}} {
		before := time.Now()
		mock := &statsMockClient{handler: func(_ context.Context, req *pb.FunctionGetTimeRangeStatsRequest) (*pb.FunctionGetTimeRangeStatsResponse, error) {
			g.Expect(req.GetUntil().AsTime().Sub(req.GetSince().AsTime())).To(gomega.Equal(time.Hour))
			g.Expect(req.HasContainerId()).To(gomega.BeFalse())
			g.Expect(req.GetRollup()).To(gomega.BeFalse())
			if params == nil {
				g.Expect(req.GetUntil().AsTime().Before(before)).To(gomega.BeFalse())
			} else {
				g.Expect(req.GetUntil().AsTime()).To(gomega.Equal(until))
			}
			return pb.FunctionGetTimeRangeStatsResponse_builder{Since: req.GetSince(), Until: req.GetUntil()}.Build(), nil
		}}
		f := &Function{client: &Client{cpClient: &clientWithConn{ModalClientClient: mock}}}
		result, err := f.Stats(t.Context(), params)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(result.InputPercentileStats).To(gomega.BeEmpty())
		g.Expect(result.ContainerPercentileStats).To(gomega.BeEmpty())
		g.Expect(result.InputSuccessCount).To(gomega.BeZero())
		g.Expect(result.AllVariants).To(gomega.BeFalse())
	}
	f := &Function{}
	for _, since := range []time.Time{until, until.Add(time.Second)} {
		_, err := f.Stats(t.Context(), &FunctionStatsParams{Since: &since, Until: &until})
		g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
	}
	rpcErr := errors.New("stats unavailable")
	f.client = &Client{cpClient: &clientWithConn{ModalClientClient: &statsMockClient{handler: func(context.Context, *pb.FunctionGetTimeRangeStatsRequest) (*pb.FunctionGetTimeRangeStatsResponse, error) {
		return nil, rpcErr
	}}}}
	_, err := f.Stats(t.Context(), nil)
	g.Expect(err).To(gomega.MatchError(rpcErr))
}

func TestFunctionInfo(t *testing.T) {
	g := gomega.NewWithT(t)

	ctx := context.Background()
	mock := &echoFunctionMockClient{g: g}
	mc := newEnvironmentServiceTestClient(t, mock)

	echo, err := mc.Functions.FromName(ctx, "libmodal-test-support", "echo_string", nil)
	g.Expect(err).To(gomega.BeNil())

	info, err := echo.Info(ctx, nil)
	g.Expect(err).To(gomega.BeNil())

	// Hack so we don't have to hardcode the Image ID
	g.Expect(info.ImageID).ToNot(gomega.BeEmpty())
	info.ImageID = ""

	fiveMinutes := 5 * time.Minute
	g.Expect(*info).To(gomega.BeEquivalentTo(FunctionInfo{
		StartupTimeout: &fiveMinutes,
		Timeout:        fiveMinutes,
		GPUs: []struct {
			GpuType string
			Count   uint32
		}{},
		Volumes: map[string]struct {
			VolumeID string
			ReadOnly bool
			SubPath  *string
		}{},
		CloudBucketMounts: map[string]struct {
			BucketName string
			BucketType string
			ReadOnly   bool
			KeyPrefix  *string
		}{},
	}))

	CPU := 2.0
	CPULimit := 3.0
	MemoryMiB := 512
	MemoryLimitMiB := 1024
	GPU := "H100:8"

	sec, err := mc.Secrets.FromName(ctx, "libmodal-test-secret", nil)
	g.Expect(err).To(gomega.BeNil())

	Secrets := []*Secret{sec}

	vol, err := mc.Volumes.FromName(ctx, "libmodal-example-volume", nil)
	g.Expect(err).To(gomega.BeNil())

	tru := true
	Volumes := map[string]*Volume{"/mnt/tmp": vol.WithMountOptions(&VolumeMountOptionsParams{&tru, nil})}
	MaxContainers := 10
	BufferContainers := 2
	ScaledownWindow := 15 * time.Second
	Timeout := 12 * time.Hour
	RoutingRegion := "us-west"

	unhydrated := echo.WithOptions(&FunctionWithOptionsParams{
		&CPU,
		&CPULimit,
		&MemoryMiB,
		&MemoryLimitMiB,
		&GPU,
		map[string]string{"ENV": "true"},
		Secrets,
		Volumes,
		nil,
		&MaxContainers,
		&BufferContainers,
		&ScaledownWindow,
		&Timeout,
		&RoutingRegion,
	}).
		WithBatching(&FunctionWithBatchingParams{10, 60 * time.Second}).
		WithConcurrency(&FunctionWithConcurrencyParams{MaxInputs: 10})

	unhydratedInfo, err := unhydrated.Info(ctx, nil)
	g.Expect(err).To(gomega.BeNil())

	g.Expect(*unhydratedInfo.CPU).To(gomega.BeEquivalentTo(2))
	g.Expect(*unhydratedInfo.CPULimit).To(gomega.BeEquivalentTo(3))
	g.Expect(*unhydratedInfo.MemoryMiB).To(gomega.BeEquivalentTo(512))
	g.Expect(*unhydratedInfo.MemoryLimitMiB).To(gomega.BeEquivalentTo(1024))
	g.Expect(unhydratedInfo.GPUs).To(gomega.BeEquivalentTo([]struct {
		GpuType string
		Count   uint32
	}{{GpuType: "H100", Count: 8}}))
	g.Expect(unhydratedInfo.EphemeralDiskMiB).To(gomega.BeNil())
	g.Expect(*unhydratedInfo.StartupTimeout).To(gomega.BeEquivalentTo(fiveMinutes))
	g.Expect(unhydratedInfo.Timeout).To(gomega.BeEquivalentTo(12 * time.Hour))
	g.Expect(unhydratedInfo.MaxRetries).To(gomega.BeNil())
	g.Expect(unhydratedInfo.Nonpreemptible).To(gomega.BeEquivalentTo(false))
	g.Expect(unhydratedInfo.Regions).To(gomega.BeNil())
	g.Expect(*unhydratedInfo.RoutingRegion).To(gomega.BeEquivalentTo("us-west"))
	g.Expect(unhydratedInfo.Cloud).To(gomega.BeNil())
	g.Expect(unhydratedInfo.ClusterInfo).To(gomega.BeNil())
	g.Expect(*unhydratedInfo.BatchingInfo).To(gomega.BeEquivalentTo(struct {
		MaxBatchSize uint32
		WaitMs       uint64
	}{MaxBatchSize: 10, WaitMs: 60000}))

	ten := uint32(10)
	g.Expect(*unhydratedInfo.ConcurrencyInfo).To(gomega.BeEquivalentTo(struct {
		MaxInputs    *uint32
		TargetInputs *uint32
	}{MaxInputs: &ten, TargetInputs: nil}))
	g.Expect(unhydratedInfo.Schedule).To(gomega.BeNil())
	g.Expect(unhydratedInfo.RestrictModalAccess).To(gomega.BeEquivalentTo(false))
	g.Expect(unhydratedInfo.BlockNetwork).To(gomega.BeEquivalentTo(false))
	g.Expect(unhydratedInfo.SingleUseContainers).To(gomega.BeEquivalentTo(false))
	g.Expect(unhydratedInfo.Volumes).To(gomega.BeEquivalentTo(
		map[string]struct {
			VolumeID string
			ReadOnly bool
			SubPath  *string
		}{
			"/mnt/tmp": {
				VolumeID: vol.VolumeID,
				ReadOnly: true,
				SubPath:  nil,
			},
		},
	))

	g.Expect(unhydratedInfo.CloudBucketMounts).To(gomega.BeEmpty())
	g.Expect(len(unhydratedInfo.SecretIDs)).To(gomega.Equal(1))
	g.Expect(unhydratedInfo.WebInfo).To(gomega.BeNil())
	g.Expect(unhydratedInfo.MethodNames).To(gomega.BeNil())
	g.Expect(unhydratedInfo.MethodDetails).To(gomega.BeNil())

	mock.boundFunction = pb.Function_builder{
		ImageId:            "im-echo",
		TimeoutSecs:        uint32(Timeout / time.Second),
		StartupTimeoutSecs: 300,
		Resources: pb.Resources_builder{
			MilliCpu:    2000,
			MilliCpuMax: 3000,
			MemoryMb:    512,
			MemoryMbMax: 1024,
			GpuConfig:   pb.GPUConfig_builder{GpuType: "H100", Count: 8}.Build(),
		}.Build(),
		SecretIds: []string{"st-test-secret", "st-env"},
		VolumeMounts: []*pb.VolumeMount{
			pb.VolumeMount_builder{MountPath: "/mnt/tmp", VolumeId: "vo-example-volume", ReadOnly: true}.Build(),
		},
		RoutingRegion:       RoutingRegion,
		BatchMaxSize:        10,
		BatchLingerMs:       60000,
		MaxConcurrentInputs: 10,
	}.Build()

	hydrated, err := unhydrated.Instance(ctx)
	g.Expect(err).To(gomega.BeNil())
	g.Expect(mock.bindRequest.GetFunctionOptions().GetSecretIds()).To(gomega.Equal([]string{"st-test-secret", "st-env"}))

	hydratedInfo, err := hydrated.Info(ctx, nil)
	g.Expect(err).To(gomega.BeNil())

	g.Expect(*hydratedInfo.CPU).To(gomega.BeEquivalentTo(*unhydratedInfo.CPU))
	g.Expect(*hydratedInfo.CPULimit).To(gomega.BeEquivalentTo(*unhydratedInfo.CPULimit))
	g.Expect(*hydratedInfo.MemoryMiB).To(gomega.BeEquivalentTo(*unhydratedInfo.MemoryMiB))
	g.Expect(*hydratedInfo.MemoryLimitMiB).To(gomega.BeEquivalentTo(*unhydratedInfo.MemoryLimitMiB))
	g.Expect(hydratedInfo.GPUs).To(gomega.BeEquivalentTo(unhydratedInfo.GPUs))
	g.Expect(hydratedInfo.EphemeralDiskMiB).To(gomega.BeEquivalentTo(unhydratedInfo.EphemeralDiskMiB))
	g.Expect(*hydratedInfo.StartupTimeout).To(gomega.BeEquivalentTo(*unhydratedInfo.StartupTimeout))
	g.Expect(hydratedInfo.Timeout).To(gomega.BeEquivalentTo(unhydratedInfo.Timeout))
	g.Expect(hydratedInfo.MaxRetries).To(gomega.BeEquivalentTo(unhydratedInfo.MaxRetries))
	g.Expect(hydratedInfo.Nonpreemptible).To(gomega.BeEquivalentTo(unhydratedInfo.Nonpreemptible))
	g.Expect(hydratedInfo.Regions).To(gomega.BeEquivalentTo(unhydratedInfo.Regions))
	g.Expect(*hydratedInfo.RoutingRegion).To(gomega.BeEquivalentTo(*unhydratedInfo.RoutingRegion))
	g.Expect(hydratedInfo.Cloud).To(gomega.BeEquivalentTo(unhydratedInfo.Cloud))
	g.Expect(hydratedInfo.ClusterInfo).To(gomega.BeEquivalentTo(unhydratedInfo.ClusterInfo))
	g.Expect(*hydratedInfo.BatchingInfo).To(gomega.BeEquivalentTo(*unhydratedInfo.BatchingInfo))
	g.Expect(*hydratedInfo.ConcurrencyInfo).To(gomega.BeEquivalentTo(*unhydratedInfo.ConcurrencyInfo))
	g.Expect(hydratedInfo.Schedule).To(gomega.BeEquivalentTo(unhydratedInfo.Schedule))
	g.Expect(hydratedInfo.RestrictModalAccess).To(gomega.BeEquivalentTo(unhydratedInfo.RestrictModalAccess))
	g.Expect(hydratedInfo.BlockNetwork).To(gomega.BeEquivalentTo(unhydratedInfo.BlockNetwork))
	g.Expect(hydratedInfo.SingleUseContainers).To(gomega.BeEquivalentTo(unhydratedInfo.SingleUseContainers))
	g.Expect(hydratedInfo.Volumes).To(gomega.BeEquivalentTo(unhydratedInfo.Volumes))
	g.Expect(hydratedInfo.CloudBucketMounts).To(gomega.BeEquivalentTo(unhydratedInfo.CloudBucketMounts))
	g.Expect(hydratedInfo.WebInfo).To(gomega.BeEquivalentTo(unhydratedInfo.WebInfo))
	g.Expect(hydratedInfo.MethodNames).To(gomega.BeEquivalentTo(unhydratedInfo.MethodNames))
	g.Expect(hydratedInfo.MethodDetails).To(gomega.BeEquivalentTo(unhydratedInfo.MethodDetails))

	// The Env has been hydrated into a secret:
	g.Expect(len(hydratedInfo.SecretIDs)).To(gomega.Equal(2))
}

type remoteRetryMockClient struct {
	pb.ModalClientClient
	outputs []*pb.FunctionGetOutputsItem
	rpcs    []string
}

func (m *remoteRetryMockClient) nextOutput(rpc string) *pb.FunctionGetOutputsItem {
	m.rpcs = append(m.rpcs, rpc)
	output := m.outputs[0]
	m.outputs = m.outputs[1:]
	return output
}

func (m *remoteRetryMockClient) FunctionMap(context.Context, *pb.FunctionMapRequest, ...grpc.CallOption) (*pb.FunctionMapResponse, error) {
	m.rpcs = append(m.rpcs, "FunctionMap")
	return pb.FunctionMapResponse_builder{
		FunctionCallId:  "fc-1",
		PipelinedInputs: []*pb.FunctionPutInputsResponseItem{pb.FunctionPutInputsResponseItem_builder{InputJwt: "in-jwt"}.Build()},
	}.Build(), nil
}

func (m *remoteRetryMockClient) FunctionGetOutputs(context.Context, *pb.FunctionGetOutputsRequest, ...grpc.CallOption) (*pb.FunctionGetOutputsResponse, error) {
	return pb.FunctionGetOutputsResponse_builder{Outputs: []*pb.FunctionGetOutputsItem{m.nextOutput("FunctionGetOutputs")}}.Build(), nil
}

func (m *remoteRetryMockClient) FunctionRetryInputs(context.Context, *pb.FunctionRetryInputsRequest, ...grpc.CallOption) (*pb.FunctionRetryInputsResponse, error) {
	m.rpcs = append(m.rpcs, "FunctionRetryInputs")
	return pb.FunctionRetryInputsResponse_builder{InputJwts: []string{"in-jwt-retry"}}.Build(), nil
}

func (m *remoteRetryMockClient) AttemptStart(context.Context, *pb.AttemptStartRequest, ...grpc.CallOption) (*pb.AttemptStartResponse, error) {
	m.rpcs = append(m.rpcs, "AttemptStart")
	return pb.AttemptStartResponse_builder{AttemptToken: "at-1"}.Build(), nil
}

func (m *remoteRetryMockClient) AttemptAwait(context.Context, *pb.AttemptAwaitRequest, ...grpc.CallOption) (*pb.AttemptAwaitResponse, error) {
	return pb.AttemptAwaitResponse_builder{Output: m.nextOutput("AttemptAwait")}.Build(), nil
}

func (m *remoteRetryMockClient) AttemptRetry(context.Context, *pb.AttemptRetryRequest, ...grpc.CallOption) (*pb.AttemptRetryResponse, error) {
	m.rpcs = append(m.rpcs, "AttemptRetry")
	return pb.AttemptRetryResponse_builder{AttemptToken: "at-2"}.Build(), nil
}

func TestFunctionRemoteInternalFailureRetries(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)

	internalFailure := pb.FunctionGetOutputsItem_builder{Result: pb.GenericResult_builder{
		Status:    pb.GenericResult_GENERIC_STATUS_INTERNAL_FAILURE,
		Exception: "lost input",
	}.Build()}.Build()
	data, err := cborSerialize("ok")
	g.Expect(err).NotTo(gomega.HaveOccurred())
	success := pb.FunctionGetOutputsItem_builder{
		Result:     pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS, Data: data}.Build(),
		DataFormat: pb.DataFormat_DATA_FORMAT_CBOR,
	}.Build()

	remote := func(inputPlaneURL string) (*remoteRetryMockClient, any, error) {
		mock := &remoteRetryMockClient{outputs: []*pb.FunctionGetOutputsItem{internalFailure, success}}
		f := &Function{
			FunctionID: "fu-1",
			handleMetadata: pb.FunctionHandleMetadata_builder{
				SupportedInputFormats: []pb.DataFormat{pb.DataFormat_DATA_FORMAT_CBOR},
				InputPlaneUrl:         &inputPlaneURL,
			}.Build(),
			client: &Client{
				cpClient:  &clientWithConn{ModalClientClient: mock},
				ipClients: map[string]*clientWithConn{inputPlaneURL: {ModalClientClient: mock}},
				logger:    slog.New(slog.DiscardHandler),
			},
		}
		output, err := f.Remote(t.Context(), nil, nil)
		return mock, output, err
	}

	cpMock, _, err := remote("")
	g.Expect(err).To(gomega.MatchError(InternalFailure{Exception: "lost input"}))
	g.Expect(cpMock.rpcs).To(gomega.Equal([]string{"FunctionMap", "FunctionGetOutputs"}))

	ipMock, output, err := remote("https://input-plane.test")
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(output).To(gomega.Equal("ok"))
	g.Expect(ipMock.rpcs).To(gomega.Equal([]string{"AttemptStart", "AttemptAwait", "AttemptRetry", "AttemptAwait"}))
}

type functionBlobMockClient struct {
	pb.ModalClientClient
	plane     string
	blobURL   string
	blobIDs   []string
	createErr error
	outputID  string
	rpcs      *[]string
}

func (m *functionBlobMockClient) record(rpc string, args ...string) {
	*m.rpcs = append(*m.rpcs, strings.TrimSpace(strings.Join(append([]string{m.plane, rpc}, args...), " ")))
}

func (m *functionBlobMockClient) FunctionBlobCreate(_ context.Context, req *pb.BlobCreateRequest, _ ...grpc.CallOption) (*pb.BlobCreateResponse, error) {
	m.record("FunctionBlobCreate", req.GetFunctionId())
	if m.createErr != nil {
		return nil, m.createErr
	}
	return m.uploadTargets([]string{"fp-a:0", "fp-b:1"}), nil
}

func (m *functionBlobMockClient) uploadTargets(ids []string) *pb.BlobCreateResponse {
	return pb.BlobCreateResponse_builder{
		BlobIds:    ids,
		UploadUrls: pb.UploadUrlList_builder{Items: []string{m.blobURL + "/fail", m.blobURL + "/put"}}.Build(),
	}.Build()
}

func (m *functionBlobMockClient) BlobCreate(_ context.Context, req *pb.BlobCreateRequest, _ ...grpc.CallOption) (*pb.BlobCreateResponse, error) {
	m.record("BlobCreate", req.GetFunctionId())
	if m.blobIDs != nil {
		return m.uploadTargets(m.blobIDs), nil
	}
	return pb.BlobCreateResponse_builder{BlobId: "bl-in", UploadUrl: proto.String(m.blobURL + "/put")}.Build(), nil
}

func (m *functionBlobMockClient) FunctionBlobGet(_ context.Context, req *pb.BlobGetRequest, _ ...grpc.CallOption) (*pb.BlobGetResponse, error) {
	m.record("FunctionBlobGet", req.GetBlobId(), req.GetFunctionId())
	return pb.BlobGetResponse_builder{DownloadUrl: m.blobURL + "/get"}.Build(), nil
}

func (m *functionBlobMockClient) BlobGet(_ context.Context, req *pb.BlobGetRequest, _ ...grpc.CallOption) (*pb.BlobGetResponse, error) {
	m.record("BlobGet", req.GetBlobId(), req.GetFunctionId())
	return pb.BlobGetResponse_builder{DownloadUrl: m.blobURL + "/get"}.Build(), nil
}

func (m *functionBlobMockClient) AttemptStart(_ context.Context, req *pb.AttemptStartRequest, _ ...grpc.CallOption) (*pb.AttemptStartResponse, error) {
	m.record("AttemptStart", req.GetInput().GetInput().GetArgsBlobId())
	return pb.AttemptStartResponse_builder{AttemptToken: "at-1"}.Build(), nil
}

func (m *functionBlobMockClient) AttemptAwait(context.Context, *pb.AttemptAwaitRequest, ...grpc.CallOption) (*pb.AttemptAwaitResponse, error) {
	return pb.AttemptAwaitResponse_builder{Output: pb.FunctionGetOutputsItem_builder{
		Result:     pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_SUCCESS, DataBlobId: &m.outputID}.Build(),
		DataFormat: pb.DataFormat_DATA_FORMAT_CBOR,
	}.Build()}.Build(), nil
}

func TestFunctionRemoteFunctionBlobs(t *testing.T) {
	t.Parallel()

	output, err := cborSerialize("ok")
	gomega.NewWithT(t).Expect(err).NotTo(gomega.HaveOccurred())
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/get":
			_, _ = w.Write(output)
		case r.URL.Path == "/fail" || r.Header.Get("Content-MD5") == "":
			w.WriteHeader(http.StatusForbidden)
		}
	}))
	t.Cleanup(server.Close)

	for _, tc := range []struct {
		name          string
		regionalBlobs bool
		legacyBlobIDs []string
		createErr     error
		outputID      string
		wantRPCs      []string
		wantErr       gomega.OmegaMatcher
	}{
		{
			name: "function blobs", regionalBlobs: true, outputID: "fp-out:0",
			wantRPCs: []string{"ip FunctionBlobCreate fu-1", "ip AttemptStart fp-b:1", "ip FunctionBlobGet fp-out:0 fu-1"},
		},
		{
			name: "function blobs off", regionalBlobs: true, createErr: status.Error(codes.FailedPrecondition, "off"), outputID: "bl-out",
			wantRPCs: []string{"ip FunctionBlobCreate fu-1", "cp BlobCreate", "ip AttemptStart bl-in", "cp BlobGet bl-out"},
		},
		{
			name: "function blobs unimplemented", regionalBlobs: true, createErr: status.Error(codes.Unimplemented, "old"), outputID: "bl-out",
			wantRPCs: []string{"ip FunctionBlobCreate fu-1", "cp BlobCreate", "ip AttemptStart bl-in", "cp BlobGet bl-out"},
		},
		{
			name: "regional blobs not enabled", legacyBlobIDs: []string{"bl-a", "bl-b"}, outputID: "fp-out:0",
			wantRPCs: []string{"cp BlobCreate", "ip AttemptStart bl-b", "ip FunctionBlobGet fp-out:0 fu-1"},
		},
		{
			name: "mismatched upload targets", legacyBlobIDs: []string{"bl-a"},
			wantRPCs: []string{"cp BlobCreate"}, wantErr: gomega.ContainSubstring("upload_urls=2, blob_ids=1"),
		},
		{
			name: "other function blob errors", regionalBlobs: true, createErr: status.Error(codes.PermissionDenied, "denied"),
			wantRPCs: []string{"ip FunctionBlobCreate fu-1"}, wantErr: gomega.ContainSubstring("denied"),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			var rpcs []string
			inputPlaneURL := "https://input-plane.test"
			cp := &functionBlobMockClient{plane: "cp", blobURL: server.URL, blobIDs: tc.legacyBlobIDs, rpcs: &rpcs}
			ip := &functionBlobMockClient{plane: "ip", blobURL: server.URL, createErr: tc.createErr, outputID: tc.outputID, rpcs: &rpcs}
			f := &Function{
				FunctionID: "fu-1",
				handleMetadata: pb.FunctionHandleMetadata_builder{
					SupportedInputFormats: []pb.DataFormat{pb.DataFormat_DATA_FORMAT_CBOR},
					InputPlaneUrl:         &inputPlaneURL,
					MaxObjectSizeBytes:    proto.Uint64(0),
					RegionalBlobsEnabled:  tc.regionalBlobs,
				}.Build(),
				client: &Client{
					cpClient:  &clientWithConn{ModalClientClient: cp},
					ipClients: map[string]*clientWithConn{inputPlaneURL: {ModalClientClient: ip}},
					logger:    slog.New(slog.DiscardHandler),
				},
			}

			got, err := f.Remote(t.Context(), []any{"input"}, nil)
			if tc.wantErr != nil {
				g.Expect(err).To(gomega.MatchError(tc.wantErr))
			} else {
				g.Expect(err).NotTo(gomega.HaveOccurred())
				g.Expect(got).To(gomega.Equal("ok"))
			}
			g.Expect(rpcs).To(gomega.Equal(tc.wantRPCs))
		})
	}
}
