package test

import (
	"context"
	"testing"
	"time"

	modal "github.com/modal-labs/modal-client/go"
	"github.com/modal-labs/modal-client/go/internal/grpcmock"
	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/emptypb"
)

func TestVolumeFromName(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()
	tc := newTestClient(t)

	volume, err := tc.Volumes.FromName(ctx, "libmodal-test-volume", &modal.VolumeFromNameParams{
		CreateIfMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(volume).ShouldNot(gomega.BeNil())
	g.Expect(volume.VolumeID).Should(gomega.HavePrefix("vo-"))
	g.Expect(volume.Name).To(gomega.Equal("libmodal-test-volume"))

	_, err = tc.Volumes.FromName(ctx, "missing-volume", nil)
	g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("Volume 'missing-volume' not found")))
}

func TestVolumeFromNameVersion(t *testing.T) {
	tests := []struct {
		name                    string
		params                  *modal.VolumeFromNameParams
		responseVersion         pb.VolumeFsVersion
		wantVersion             pb.VolumeFsVersion
		wantCreationType        pb.ObjectCreationType
		wantError               string
		expectVolumeGetOrCreate bool
	}{
		{
			name:                    "v2 with create if missing",
			params:                  &modal.VolumeFromNameParams{Version: 2, CreateIfMissing: true},
			responseVersion:         pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			wantVersion:             pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			wantCreationType:        pb.ObjectCreationType_OBJECT_CREATION_TYPE_CREATE_IF_MISSING,
			expectVolumeGetOrCreate: true,
		},
		{
			name:                    "v2 rejects v1",
			params:                  &modal.VolumeFromNameParams{Version: 2},
			responseVersion:         pb.VolumeFsVersion_VOLUME_FS_VERSION_V1,
			wantVersion:             pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			wantError:               "Volume 'test-volume' exists but has version v1, not v2 as requested. To access this Volume, either omit the version parameter or use the correct version.",
			expectVolumeGetOrCreate: true,
		},
		{
			name:                    "v1 accepts unspecified response",
			params:                  &modal.VolumeFromNameParams{Version: 1},
			responseVersion:         pb.VolumeFsVersion_VOLUME_FS_VERSION_UNSPECIFIED,
			wantVersion:             pb.VolumeFsVersion_VOLUME_FS_VERSION_V1,
			expectVolumeGetOrCreate: true,
		},
		{
			name:                    "v2 accepts v2 response",
			params:                  &modal.VolumeFromNameParams{Version: 2},
			responseVersion:         pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			wantVersion:             pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			expectVolumeGetOrCreate: true,
		},
		{
			name:      "invalid version does not make an RPC",
			params:    &modal.VolumeFromNameParams{Version: 3},
			wantError: "VolumeFS version must be either 1 or 2",
		},
		{
			name:                    "omitted version accepts any response",
			responseVersion:         pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
			wantVersion:             pb.VolumeFsVersion_VOLUME_FS_VERSION_UNSPECIFIED,
			expectVolumeGetOrCreate: true,
		},
	}

	for _, tt := range tests {
		tt := tt
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := newGRPCMockClient(t)

			if tt.expectVolumeGetOrCreate {
				grpcmock.HandleUnary(mock, "/VolumeGetOrCreate",
					func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
						g.Expect(req.GetVersion()).To(gomega.Equal(tt.wantVersion))
						g.Expect(req.GetObjectCreationType()).To(gomega.Equal(tt.wantCreationType))
						return pb.VolumeGetOrCreateResponse_builder{
							VolumeId: "vo-test",
							Metadata: pb.VolumeMetadata_builder{Version: tt.responseVersion}.Build(),
						}.Build(), nil
					},
				)
			}

			volume, err := mock.Volumes.FromName(t.Context(), "test-volume", tt.params)
			if tt.wantError != "" {
				g.Expect(err).Should(gomega.HaveOccurred())
				g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
				g.Expect(err).Should(gomega.MatchError("InvalidError: " + tt.wantError))
			} else {
				g.Expect(err).ShouldNot(gomega.HaveOccurred())
				g.Expect(volume).ShouldNot(gomega.BeNil())
			}
			g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
		})
	}
}

func TestVolumeEphemeral(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	tc := newTestClient(t)

	volume, err := tc.Volumes.Ephemeral(t.Context(), nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer volume.CloseEphemeral()
	g.Expect(volume.Name).To(gomega.BeEmpty())
	g.Expect(volume.VolumeID).Should(gomega.HavePrefix("vo-"))
}

func TestVolumeDeleteSuccess(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "/VolumeGetOrCreate",
		func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
			return pb.VolumeGetOrCreateResponse_builder{
				VolumeId: "vo-test-123",
			}.Build(), nil
		},
	)

	grpcmock.HandleUnary(
		mock, "/VolumeDelete",
		func(req *pb.VolumeDeleteRequest) (*emptypb.Empty, error) {
			g.Expect(req.GetVolumeId()).To(gomega.Equal("vo-test-123"))
			return &emptypb.Empty{}, nil
		},
	)

	err := mock.Volumes.Delete(ctx, "test-volume", nil)
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestVolumeDeleteWithAllowMissing(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "/VolumeGetOrCreate",
		func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
			return nil, modal.NotFoundError{Exception: "Volume 'missing' not found"}
		},
	)

	err := mock.Volumes.Delete(ctx, "missing", &modal.VolumeDeleteParams{
		AllowMissing: true,
	})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestVolumeDeleteWithAllowMissingDeleteRPCNotFound(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(mock, "/VolumeGetOrCreate",
		func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
			return pb.VolumeGetOrCreateResponse_builder{VolumeId: "vo-test-123"}.Build(), nil
		},
	)

	grpcmock.HandleUnary(mock, "/VolumeDelete",
		func(req *pb.VolumeDeleteRequest) (*emptypb.Empty, error) {
			return nil, status.Errorf(codes.NotFound, "Volume not found")
		},
	)

	err := mock.Volumes.Delete(ctx, "test-volume", &modal.VolumeDeleteParams{AllowMissing: true})
	g.Expect(err).ShouldNot(gomega.HaveOccurred())
	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestVolumeDeleteWithAllowMissingFalseThrows(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	ctx := t.Context()

	mock := newGRPCMockClient(t)

	grpcmock.HandleUnary(
		mock, "/VolumeGetOrCreate",
		func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
			return nil, modal.NotFoundError{Exception: "Volume 'missing' not found"}
		},
	)

	err := mock.Volumes.Delete(ctx, "missing", &modal.VolumeDeleteParams{
		AllowMissing: false,
	})
	g.Expect(err).Should(gomega.HaveOccurred())
	var notFoundErr modal.NotFoundError
	g.Expect(err).Should(gomega.BeAssignableToTypeOf(notFoundErr))

	g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
}

func TestVolumeListDir(t *testing.T) {
	t.Parallel()

	entry := func(path string, fileType pb.FileEntry_FileType, mtime, size uint64) *pb.FileEntry {
		return pb.FileEntry_builder{Path: path, Type: fileType, Mtime: mtime, Size: size}.Build()
	}
	fromName := func(mock *grpcmock.MockClient, version pb.VolumeFsVersion) *modal.Volume {
		grpcmock.HandleUnary(mock, "/VolumeGetOrCreate",
			func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
				return pb.VolumeGetOrCreateResponse_builder{
					VolumeId: "vo-test",
					Metadata: pb.VolumeMetadata_builder{Version: version}.Build(),
				}.Build(), nil
			},
		)
		volume, err := mock.Volumes.FromName(t.Context(), "test-volume", nil)
		gomega.NewWithT(t).Expect(err).ShouldNot(gomega.HaveOccurred())
		return volume
	}

	t.Run("v2 returns every batch in order", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
			func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
				g.Expect(req.GetVolumeId()).To(gomega.Equal("vo-test"))
				g.Expect(req.GetPath()).To(gomega.Equal("v2/entries"))
				g.Expect(req.GetRecursive()).To(gomega.BeTrue())
				g.Expect(req.HasMaxEntries()).To(gomega.BeFalse())
				return []*pb.VolumeListFiles2Response{
					pb.VolumeListFiles2Response_builder{Entries: []*pb.FileEntry{
						entry("v2/entries/a", pb.FileEntry_DIRECTORY, 100, 0),
					}}.Build(),
					pb.VolumeListFiles2Response_builder{}.Build(),
					pb.VolumeListFiles2Response_builder{Entries: []*pb.FileEntry{
						entry("v2/entries/a/b.json", pb.FileEntry_FILE, 200, 42),
						entry("v2/entries/a/link", pb.FileEntry_SYMLINK, 300, 7),
						entry("v2/entries/a/fifo", pb.FileEntry_FIFO, 400, 0),
						entry("v2/entries/a/sock", pb.FileEntry_SOCKET, 500, 0),
						entry("v2/entries/a/unknown", pb.FileEntry_UNSPECIFIED, 600, 0),
					}}.Build(),
				}, nil
			},
		)

		entries, err := volume.ListDir(t.Context(), "v2/entries", &modal.VolumeListDirParams{Recursive: true})
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(entries).To(gomega.Equal([]modal.FileEntry{
			{Path: "v2/entries/a", Type: modal.FileTypeDirectory, Mtime: time.Unix(100, 0), Size: 0},
			{Path: "v2/entries/a/b.json", Type: modal.FileTypeFile, Mtime: time.Unix(200, 0), Size: 42},
			{Path: "v2/entries/a/link", Type: modal.FileTypeSymlink, Mtime: time.Unix(300, 0), Size: 7},
			{Path: "v2/entries/a/fifo", Type: modal.FileTypeFIFO, Mtime: time.Unix(400, 0), Size: 0},
			{Path: "v2/entries/a/sock", Type: modal.FileTypeSocket, Mtime: time.Unix(500, 0), Size: 0},
			{Path: "v2/entries/a/unknown", Type: modal.FileTypeUnspecified, Mtime: time.Unix(600, 0), Size: 0},
		}))
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})

	t.Run("v1 uses VolumeListFiles and is not recursive by default", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_UNSPECIFIED)

		grpcmock.HandleServerStream(mock, "/VolumeListFiles",
			func(req *pb.VolumeListFilesRequest) ([]*pb.VolumeListFilesResponse, error) {
				g.Expect(req.GetRecursive()).To(gomega.BeFalse())
				return []*pb.VolumeListFilesResponse{
					pb.VolumeListFilesResponse_builder{Entries: []*pb.FileEntry{
						entry("data.bin", pb.FileEntry_FILE, 5, 9),
					}}.Build(),
				}, nil
			},
		)

		entries, err := volume.ListDir(t.Context(), "/", nil)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(entries).To(gomega.Equal([]modal.FileEntry{
			{Path: "data.bin", Type: modal.FileTypeFile, Mtime: time.Unix(5, 0), Size: 9},
		}))
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})

	t.Run("mount options keep the Volume listable", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		readOnly := true
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2).
			WithMountOptions(&modal.VolumeMountOptionsParams{ReadOnly: &readOnly})

		grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
			func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
				return nil, nil
			},
		)

		entries, err := volume.ListDir(t.Context(), "empty", nil)
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(entries).To(gomega.BeEmpty())
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})

	t.Run("missing path is NotFoundError", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
			func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
				return nil, status.Error(codes.NotFound, "path /missing does not exist")
			},
		)

		_, err := volume.ListDir(t.Context(), "missing", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.NotFoundError{}))
		g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("path /missing does not exist")))
	})

	t.Run("error after a batch discards the partial listing", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
			func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
				return []*pb.VolumeListFiles2Response{
					pb.VolumeListFiles2Response_builder{Entries: []*pb.FileEntry{
						entry("a", pb.FileEntry_FILE, 1, 1),
					}}.Build(),
				}, status.Error(codes.Unavailable, "connection lost")
			},
		)

		var seen []string
		var iterErr error
		for e, err := range volume.IterDir(t.Context(), "/", nil) {
			if err != nil {
				iterErr = err
				break
			}
			seen = append(seen, e.Path)
		}
		g.Expect(seen).To(gomega.Equal([]string{"a"}))
		g.Expect(iterErr).Should(gomega.MatchError(gomega.ContainSubstring("connection lost")))

		grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
			func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
				return []*pb.VolumeListFiles2Response{
					pb.VolumeListFiles2Response_builder{Entries: []*pb.FileEntry{
						entry("a", pb.FileEntry_FILE, 1, 1),
					}}.Build(),
				}, status.Error(codes.Unavailable, "connection lost")
			},
		)
		entries, err := volume.ListDir(t.Context(), "/", nil)
		g.Expect(err).Should(gomega.HaveOccurred())
		g.Expect(entries).To(gomega.BeNil())
	})

	for _, version := range []pb.VolumeFsVersion{
		pb.VolumeFsVersion_VOLUME_FS_VERSION_V1,
		pb.VolumeFsVersion_VOLUME_FS_VERSION_V2,
	} {
		t.Run("stopping early cancels the call for "+version.String(), func(t *testing.T) {
			t.Parallel()
			g := gomega.NewWithT(t)
			mock := grpcmock.NewMockClient()
			volume := fromName(mock, version)

			entries := []*pb.FileEntry{entry("a", pb.FileEntry_FILE, 1, 1), entry("b", pb.FileEntry_FILE, 1, 1)}
			grpcmock.HandleServerStream(mock, "/VolumeListFiles",
				func(req *pb.VolumeListFilesRequest) ([]*pb.VolumeListFilesResponse, error) {
					return []*pb.VolumeListFilesResponse{
						pb.VolumeListFilesResponse_builder{Entries: entries}.Build(),
						pb.VolumeListFilesResponse_builder{Entries: entries}.Build(),
					}, nil
				},
			)
			grpcmock.HandleServerStream(mock, "/VolumeListFiles2",
				func(req *pb.VolumeListFiles2Request) ([]*pb.VolumeListFiles2Response, error) {
					return []*pb.VolumeListFiles2Response{
						pb.VolumeListFiles2Response_builder{Entries: entries}.Build(),
						pb.VolumeListFiles2Response_builder{Entries: entries}.Build(),
					}, nil
				},
			)

			ctx := t.Context()
			for _, err := range volume.IterDir(ctx, "/", nil) {
				g.Expect(err).ShouldNot(gomega.HaveOccurred())
				break
			}

			streams := mock.StreamContexts()
			g.Expect(streams).To(gomega.HaveLen(1))
			g.Expect(streams[0].Err()).To(gomega.MatchError(context.Canceled))
			g.Expect(ctx.Err()).ShouldNot(gomega.HaveOccurred())
		})
	}

	t.Run("rejects globs and Volumes not from the client", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		_, err := volume.ListDir(t.Context(), "v2/**", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))

		_, err = (&modal.Volume{VolumeID: "vo-test"}).ListDir(t.Context(), "/", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})
}

func TestVolumeRemoveFile(t *testing.T) {
	t.Parallel()

	fromName := func(mock *grpcmock.MockClient, version pb.VolumeFsVersion) *modal.Volume {
		grpcmock.HandleUnary(mock, "/VolumeGetOrCreate",
			func(req *pb.VolumeGetOrCreateRequest) (*pb.VolumeGetOrCreateResponse, error) {
				return pb.VolumeGetOrCreateResponse_builder{
					VolumeId: "vo-test",
					Metadata: pb.VolumeMetadata_builder{Version: version}.Build(),
				}.Build(), nil
			},
		)
		volume, err := mock.Volumes.FromName(t.Context(), "test-volume", nil)
		gomega.NewWithT(t).Expect(err).ShouldNot(gomega.HaveOccurred())
		return volume
	}

	t.Run("v2 uses VolumeRemoveFile2", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleUnary(mock, "/VolumeRemoveFile2",
			func(req *pb.VolumeRemoveFile2Request) (*emptypb.Empty, error) {
				g.Expect(req.GetVolumeId()).To(gomega.Equal("vo-test"))
				g.Expect(req.GetPath()).To(gomega.Equal("a/dir"))
				g.Expect(req.GetRecursive()).To(gomega.BeTrue())
				return &emptypb.Empty{}, nil
			},
		)

		err := volume.RemoveFile(t.Context(), "a/dir", &modal.VolumeRemoveFileParams{Recursive: true})
		g.Expect(err).ShouldNot(gomega.HaveOccurred())
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})

	t.Run("v1 uses VolumeRemoveFile and is not recursive by default", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V1)

		grpcmock.HandleUnary(mock, "/VolumeRemoveFile",
			func(req *pb.VolumeRemoveFileRequest) (*emptypb.Empty, error) {
				g.Expect(req.GetVolumeId()).To(gomega.Equal("vo-test"))
				g.Expect(req.GetPath()).To(gomega.Equal("a/file"))
				g.Expect(req.GetRecursive()).To(gomega.BeFalse())
				return &emptypb.Empty{}, nil
			},
		)

		g.Expect(volume.RemoveFile(t.Context(), "a/file", nil)).To(gomega.Succeed())
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})

	t.Run("missing path is NotFoundError", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleUnary(mock, "/VolumeRemoveFile2",
			func(req *pb.VolumeRemoveFile2Request) (*emptypb.Empty, error) {
				return nil, status.Error(codes.NotFound, "path /missing does not exist")
			},
		)

		err := volume.RemoveFile(t.Context(), "missing", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.NotFoundError{}))
		g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("path /missing does not exist")))
	})

	t.Run("other errors are returned", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2)

		grpcmock.HandleUnary(mock, "/VolumeRemoveFile2",
			func(req *pb.VolumeRemoveFile2Request) (*emptypb.Empty, error) {
				return nil, status.Error(codes.InvalidArgument, "is a directory")
			},
		)

		err := volume.RemoveFile(t.Context(), "a/dir", nil)
		g.Expect(err).Should(gomega.MatchError(gomega.ContainSubstring("is a directory")))
		g.Expect(err).ShouldNot(gomega.BeAssignableToTypeOf(modal.NotFoundError{}))
	})

	t.Run("makes no call for a read-only Volume or one not from the client", func(t *testing.T) {
		t.Parallel()
		g := gomega.NewWithT(t)
		mock := grpcmock.NewMockClient()
		readOnly := true
		volume := fromName(mock, pb.VolumeFsVersion_VOLUME_FS_VERSION_V2).
			WithMountOptions(&modal.VolumeMountOptionsParams{ReadOnly: &readOnly})

		err := volume.RemoveFile(t.Context(), "a", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))

		err = (&modal.Volume{VolumeID: "vo-test"}).RemoveFile(t.Context(), "a", nil)
		g.Expect(err).Should(gomega.BeAssignableToTypeOf(modal.InvalidError{}))
		g.Expect(mock.AssertExhausted()).ShouldNot(gomega.HaveOccurred())
	})
}
