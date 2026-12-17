package lam

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
)

var (
	swiftOnce      sync.Once
	cachedSwiftC   string
	cachedSwiftSDK string
	cachedSwiftVFS string
	cachedSwiftErr error
)

func detectSwiftToolchain() {
	swiftOnce.Do(func() {
		if runtime.GOOS != "darwin" {
			cachedSwiftErr = fmt.Errorf("swiftc codegen testing requires macOS")
			return
		}
		var candidates []string
		if envSC := strings.TrimSpace(os.Getenv("SWIFTC")); envSC != "" {
			candidates = append(candidates, envSC)
		}
		candidates = append(candidates,
			"/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc",
			"/Library/Developer/CommandLineTools/usr/bin/swiftc",
			"swiftc",
		)
		for _, cand := range candidates {
			resolved, err := exec.LookPath(cand)
			if err != nil {
				continue
			}
			if err := exec.Command(resolved, "--version").Run(); err == nil {
				cachedSwiftC = resolved
				break
			}
		}
		if cachedSwiftC == "" {
			cachedSwiftErr = fmt.Errorf("no working swiftc found")
			return
		}

		// Match SDK to the selected `swiftc` toolchain root first:
		var sdkCandidates []string
		if envSDK := strings.TrimSpace(os.Getenv("SDKROOT")); envSDK != "" {
			sdkCandidates = append(sdkCandidates, envSDK)
		}
		if strings.HasPrefix(cachedSwiftC, "/Applications/Xcode.app/") {
			sdkCandidates = append(sdkCandidates,
				"/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
			)
		} else if strings.HasPrefix(cachedSwiftC, "/Library/Developer/CommandLineTools/") {
			sdkCandidates = append(sdkCandidates,
				"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
			)
		}
		sdkCandidates = append(sdkCandidates,
			"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
			"/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
		)
		for _, sdk := range sdkCandidates {
			if info, err := os.Stat(sdk); err == nil && info.IsDir() {
				cachedSwiftSDK = sdk
				break
			}
		}

		// Work around Apple CommandLineTools 16.3 shipping both `bridging.modulemap` and stale `module.modulemap`
		// inside `/Library/Developer/CommandLineTools/usr/include/swift` (which causes a `redefinition of module 'SwiftBridging'` error).
		const cltSwiftInc = "/Library/Developer/CommandLineTools/usr/include/swift"
		if _, err1 := os.Stat(filepath.Join(cltSwiftInc, "bridging.modulemap")); err1 == nil {
			if _, err2 := os.Stat(filepath.Join(cltSwiftInc, "module.modulemap")); err2 == nil {
				vfsDir := filepath.Join(os.TempDir(), "lam_swift_clt_vfs")
				if mkErr := os.MkdirAll(vfsDir, 0755); mkErr == nil {
					emptyMM := filepath.Join(vfsDir, "empty.modulemap")
					_ = os.WriteFile(emptyMM, nil, 0644)
					type vfsEntry struct {
						Name             string `json:"name"`
						Type             string `json:"type"`
						ExternalContents string `json:"external-contents,omitempty"`
					}
					type vfsRoot struct {
						Name     string     `json:"name"`
						Type     string     `json:"type"`
						Contents []vfsEntry `json:"contents"`
					}
					type vfsDoc struct {
						Version       int       `json:"version"`
						CaseSensitive bool      `json:"case-sensitive"`
						Roots         []vfsRoot `json:"roots"`
					}
					raw, mErr := json.Marshal(vfsDoc{
						Version:       0,
						CaseSensitive: false,
						Roots: []vfsRoot{{
							Name: cltSwiftInc,
							Type: "directory",
							Contents: []vfsEntry{{
								Name:             "module.modulemap",
								Type:             "file",
								ExternalContents: emptyMM,
							}},
						}},
					})
					if mErr == nil {
						vfsPath := filepath.Join(vfsDir, "vfs.yaml")
						if wErr := os.WriteFile(vfsPath, raw, 0644); wErr == nil {
							cachedSwiftVFS = vfsPath
						}
					}
				}
			}
		}
	})
}

// HasSwiftCompiler reports whether a working `swiftc` + macOS Metal SDK toolchain is available on this host.
func HasSwiftCompiler() bool {
	detectSwiftToolchain()
	return cachedSwiftErr == nil && cachedSwiftC != ""
}

// BuildSwiftCommand constructs an `exec.Cmd` invoking `swiftc` with `-swift-version 6`, explicit SDK,
// `/tmp` module cache, and any required CommandLineTools VFS modulemap overlay.
func BuildSwiftCommand(outBin string, parseAsLibrary bool, swiftFiles ...string) (*exec.Cmd, error) {
	detectSwiftToolchain()
	if cachedSwiftErr != nil {
		return nil, cachedSwiftErr
	}
	cacheDir := filepath.Join(os.TempDir(), "lam_swift_module_cache")
	_ = os.MkdirAll(cacheDir, 0755)

	var args []string
	if cachedSwiftSDK != "" {
		args = append(args, "-sdk", cachedSwiftSDK)
	}
	args = append(args, "-module-cache-path", cacheDir, "-swift-version", "6")
	if cachedSwiftVFS != "" {
		args = append(args, "-vfsoverlay", cachedSwiftVFS, "-Xcc", "-ivfsoverlay", "-Xcc", cachedSwiftVFS)
	}
	if parseAsLibrary {
		args = append(args, "-parse-as-library")
	}
	if outBin == "" {
		args = append(args, "-typecheck")
	} else {
		args = append(args, "-O", "-o", outBin)
	}
	args = append(args, swiftFiles...)
	return exec.Command(cachedSwiftC, args...), nil
}
