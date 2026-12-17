package stdlib

import (
	"embed"
	"io/fs"
	"strings"
)

// FS embeds the bundled Laminate standard library (`stdlib/*.lam`) directly into the `lam` binary (§2.3)
// so `import stdlib.*` resolves in memory without touching the filesystem or creating temporary directories.
//
//go:embed *.lam
var FS embed.FS

// VirtualPrefix marks virtual in-memory paths backed by `stdlib.FS`.
const VirtualPrefix = "<bundled-stdlib>/"

// ResolveVirtualLamFiles returns in-memory virtual `.lam` paths from `FS` for `stdlib.<mod>` (or `stdlib`),
// without creating any temporary directories on disk.
func ResolveVirtualLamFiles(segs []string) []string {
	if len(segs) != 2 || segs[0] != "stdlib" {
		return nil
	}
	name := segs[1] + ".lam"
	if info, err := fs.Stat(FS, name); err == nil && !info.IsDir() {
		return []string{VirtualPrefix + name}
	}
	return nil
}

// ReadVirtualFile reads a `<bundled-stdlib>/<file>.lam` path directly from `FS`.
func ReadVirtualFile(vpath string) ([]byte, bool, error) {
	if !strings.HasPrefix(vpath, VirtualPrefix) {
		return nil, false, nil
	}
	rel := strings.TrimPrefix(vpath, VirtualPrefix)
	data, err := FS.ReadFile(rel)
	return data, true, err
}
