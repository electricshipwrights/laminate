package lam

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Regression test: multiplying two symbolic dimension witnesses (`mat.rows * mat.cols`)
// must preserve the symbolic product LayDim (`M*N`) so separate `(0 until mat.rows * mat.cols)`
// buffers agree on symbolic dimension during Swift/Metal lowering (`Buffer.zip`).
func TestSymbolicDimWitnessMulPropagatesProduct(t *testing.T) {
	src := `package test.dimmul

@grad
kernel def twice2d[M, N](a: Buf[F64, M], b: Buf[F64, N]): (Buf[F64, M], Buf[F64, M]) = {
  val mat = a.tabulate2d(b) { (x, y) => x * y + 1.0 }
  val r1 = (0 until M).reduce2d(0 until N, 0.0) { (i, j) => mat(i, j) * a(i) }
  val r2 = (0 until M).reduce2d(0 until N, 0.0) { (i, j) => mat(i, j) * b(j) }
  (r1, r2)
}
`
	layPath := filepath.Join(t.TempDir(), "dimmul.lay")
	if err := os.WriteFile(layPath, []byte(src), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}
	for _, kd := range c.Kernels {
		if _, err := LowerLayKernel(c, kd); err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", kd.Selector, err)
		}
	}
}
