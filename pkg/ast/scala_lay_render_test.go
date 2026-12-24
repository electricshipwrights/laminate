package ast

import (
	"strings"
	"testing"
)

func TestRenderAnnotValidRGB32FAndRGBA32F(t *testing.T) {
	src := `
package test.render_ok

case class RGB(r: F32, g: F32, b: F32)
case class RGBA(r: F32, g: F32, b: F32, a: F32)
case class Cfg(width: I32, height: I32, jitterX: F32, jitterY: F32, outputLinear: Bool)

@render(
  width = cfg.width,
  height = cfg.height,
  format = RGB32F,
  jitter = (cfg.jitterX, cfg.jitterY),
  outputLinear = cfg.outputLinear,
  toneMap = AcesNarkowicz(exposure = 1.12),
)
kernel def render_rgb[N](cfg: Cfg): Buf[RGB, N] = {
  (0 until N).map { _ => RGB(1.0, 0.5, 0.25) }.toBuf
}

@grad
@render(width = w, height = h, format = RGBA32F, toneMap = None)
kernel def render_rgba[N](w: I32, h: I32, gain: F32): Buf[RGBA, N] = {
  (0 until N).map { _ => RGBA(gain, gain, gain, 1.0) }.toBuf
}
`
	c, err := ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLayString failed: %v", err)
	}
	km := c.KernelMap()
	rgb, ok := km["render_rgb"]
	if !ok || rgb.Render == nil {
		t.Fatalf("expected render_rgb with RenderSpec")
	}
	if rgb.Render.Format != "rgb32f" || rgb.Render.PixelDim != "N" ||
		rgb.Render.WidthPath != "cfg.width" || rgb.Render.HeightPath != "cfg.height" ||
		rgb.Render.JitterXPath != "cfg.jitterX" || rgb.Render.JitterYPath != "cfg.jitterY" ||
		rgb.Render.OutputLinearPath != "cfg.outputLinear" ||
		rgb.Render.ToneMap == nil || rgb.Render.ToneMap.Curve != "aces-narkowicz" || rgb.Render.ToneMap.Exposure != 1.12 {
		t.Fatalf("unexpected rgb RenderSpec: %+v (toneMap=%+v)", rgb.Render, rgb.Render.ToneMap)
	}

	rgba, ok := km["render_rgba"]
	if !ok || rgba.Render == nil {
		t.Fatalf("expected render_rgba with RenderSpec")
	}
	if rgba.Render.Format != "rgba32f" || rgba.Render.PixelDim != "N" ||
		rgba.Render.WidthPath != "w" || rgba.Render.HeightPath != "h" ||
		rgba.Render.ToneMap == nil || rgba.Render.ToneMap.Curve != "none" {
		t.Fatalf("unexpected rgba RenderSpec: %+v", rgba.Render)
	}
}

func TestRenderAnnotErrors(t *testing.T) {
	cases := []struct {
		name    string
		src     string
		wantErr string
	}{
		{
			name: "on non-kernel def",
			src: `
package test.r1
@render(width = w, height = h, format = RGB32F)
def f(w: I32, h: I32): F32 = { 1.0 }
`,
			wantErr: "'@render' can only annotate a top-level 'kernel def'",
		},
		{
			name: "bad field path",
			src: `
package test.r2
case class RGB(r: F32, g: F32, b: F32)
case class Cfg(width: I32)
@render(width = cfg.width, height = cfg.missing, format = RGB32F)
kernel def k[N](cfg: Cfg): Buf[RGB, N] = { (0 until N).map { _ => RGB(0.0, 0.0, 0.0) }.toBuf }
`,
			wantErr: "has no field \"missing\"",
		},
		{
			name: "wrong width type",
			src: `
package test.r3
case class RGB(r: F32, g: F32, b: F32)
@render(width = w, height = h, format = RGB32F)
kernel def k[N](w: F32, h: I32): Buf[RGB, N] = { (0 until N).map { _ => RGB(0.0, 0.0, 0.0) }.toBuf }
`,
			wantErr: "expected 'I32'",
		},
		{
			name: "wrong channel count for RGBA32F",
			src: `
package test.r4
case class RGB(r: F32, g: F32, b: F32)
@render(width = w, height = h, format = RGBA32F)
kernel def k[N](w: I32, h: I32): Buf[RGB, N] = { (0 until N).map { _ => RGB(0.0, 0.0, 0.0) }.toBuf }
`,
			wantErr: "exactly 4 F32 leaves",
		},
		{
			name: "non-buf return",
			src: `
package test.r5
@render(width = w, height = h, format = RGB32F)
kernel def k(w: I32, h: I32): F32 = { 1.0 }
`,
			wantErr: "must return 'Buf[Vec3[F32], N]' or 'Buf[Vec4[F32], N]'",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("expected error containing %q, got: %v", tc.wantErr, err)
			}
		})
	}
}
